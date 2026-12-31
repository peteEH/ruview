/**
 * RuView ESP32-S3 / ESP32-C3 Wi-Fi CSI Node Firmware
 *
 * Supports two roles selectable via `idf.py menuconfig` -> RuView CSI Node Configuration:
 *   1. RX Node (default): Connects to 2.4 GHz Wi-Fi, enables esp_wifi_set_csi_rx_cb(),
 *      copies CSI records into a FreeRTOS queue, and streams compact RVCSI1 UDP frames
 *      (and optional Espressif CSI_DATA CSV over UART) to the RuView host server.
 *   2. TX Beacon Node: Sends periodic ESP-NOW broadcast packets on a fixed 2.4 GHz channel
 *      so one or more RX nodes receive steady, router-independent CSI frames.
 *
 * Compatible with ESP-IDF v5.x on both ESP32-S3 and ESP32-C3.
 */

#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"
#include "lwip/inet.h"

static const char *TAG = "ruview_csi";

#define RVCSI_MAGIC "RVCSI1"
#define MAX_CSI_IQ_BYTES 256   // 128 subcarriers * (I, Q)
#define CSI_QUEUE_DEPTH  16

typedef struct __attribute__((packed)) {
    char     magic[6];     // "RVCSI1"
    uint8_t  node_id;      // 1..255
    uint8_t  channel;      // 1..13
    uint32_t seq;          // Frame counter
    uint64_t ts_us;        // Microsecond timestamp
    int8_t   rssi;         // dBm
    int8_t   noise_floor;  // dBm
    uint8_t  sig_mode;     // 0=11b/g, 1=HT(11n)
    uint8_t  bw;           // 0=20MHz, 1=40MHz
    uint8_t  mac[6];       // Transmitter MAC
    uint16_t iq_len;       // Number of signed int8 bytes (2 * subcarriers)
} rvcsi_header_t;

typedef struct {
    rvcsi_header_t hdr;
    int8_t iq[MAX_CSI_IQ_BYTES];
} rvcsi_packet_t;

#if CONFIG_RUVIEW_ROLE_RX_NODE

static QueueHandle_t s_csi_queue = NULL;
static EventGroupHandle_t s_wifi_events = NULL;
static const int WIFI_CONNECTED_BIT = BIT0;
static volatile uint32_t s_seq = 0;
static volatile int64_t s_last_forward_us = 0;
static const int64_t MIN_INTERVAL_US = (1000000 / CONFIG_RUVIEW_TARGET_SAMPLE_HZ);
static uint8_t s_filter_mac[6] = {0};
static bool s_filter_mac_enabled = false;

static bool parse_mac_string(const char *str, uint8_t out[6])
{
    if (!str || strlen(str) == 0) {
        return false;
    }
    unsigned int b[6];
    if (sscanf(str, "%x:%x:%x:%x:%x:%x", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) {
        return false;
    }
    for (int i = 0; i < 6; i++) {
        out[i] = (uint8_t)(b[i] & 0xFF);
    }
    return true;
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "Connected, IP: " IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

/**
 * Keep CSI RX callback short and non-blocking: filter MAC, rate-limit, copy into queue, return.
 */
static void csi_rx_callback(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->len <= 0 || !s_csi_queue) {
        return;
    }

    // Filter transmitter MAC before rate-limiting so neighbor traffic never steals a slot
    if (s_filter_mac_enabled && memcmp(info->mac, s_filter_mac, 6) != 0) {
        return;
    }

    int64_t now_us = esp_timer_get_time();
    if ((now_us - s_last_forward_us) < MIN_INTERVAL_US) {
        return;
    }
    s_last_forward_us = now_us;

    rvcsi_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt.hdr));
    memcpy(pkt.hdr.magic, RVCSI_MAGIC, 6);
    pkt.hdr.node_id = (uint8_t)CONFIG_RUVIEW_NODE_ID;
    pkt.hdr.channel = (uint8_t)info->rx_ctrl.channel;
    pkt.hdr.seq = __sync_add_and_fetch(&s_seq, 1);
    pkt.hdr.ts_us = (uint64_t)now_us;
    pkt.hdr.rssi = (int8_t)info->rx_ctrl.rssi;
    pkt.hdr.noise_floor = (int8_t)info->rx_ctrl.noise_floor;
    pkt.hdr.sig_mode = (uint8_t)info->rx_ctrl.sig_mode;
    pkt.hdr.bw = (uint8_t)info->rx_ctrl.cwb;
    memcpy(pkt.hdr.mac, info->mac, 6);

    uint16_t copy_len = (info->len > MAX_CSI_IQ_BYTES) ? MAX_CSI_IQ_BYTES : (uint16_t)info->len;
    pkt.hdr.iq_len = copy_len;
    memcpy(pkt.iq, info->buf, copy_len);

    // Drop newest frame if queue is full rather than blocking the Wi-Fi task
    xQueueSend(s_csi_queue, &pkt, 0);
}

#if CONFIG_RUVIEW_SERIAL_CSV
static void print_csv_frame(const rvcsi_packet_t *pkt)
{
    printf("CSI_DATA,%u,%02x:%02x:%02x:%02x:%02x:%02x,%d,%u,%u,%u,%d,%" PRIu64 ",%u,\"[",
           (unsigned)pkt->hdr.seq,
           pkt->hdr.mac[0], pkt->hdr.mac[1], pkt->hdr.mac[2],
           pkt->hdr.mac[3], pkt->hdr.mac[4], pkt->hdr.mac[5],
           (int)pkt->hdr.rssi,
           (unsigned)pkt->hdr.sig_mode,
           (unsigned)pkt->hdr.bw,
           (unsigned)pkt->hdr.channel,
           (int)pkt->hdr.noise_floor,
           pkt->hdr.ts_us,
           (unsigned)pkt->hdr.iq_len);

    for (uint16_t i = 0; i < pkt->hdr.iq_len; i++) {
        printf("%s%d", (i == 0) ? "" : ",", (int)pkt->iq[i]);
    }
    printf("]\"\n");
}
#endif

static void udp_sender_task(void *arg)
{
    struct sockaddr_in dest = {
        .sin_family = AF_INET,
        .sin_port = htons(CONFIG_RUVIEW_HOST_PORT),
        .sin_addr.s_addr = inet_addr(CONFIG_RUVIEW_HOST_IP),
    };

    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Failed to create UDP socket");
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "Streaming RVCSI1 UDP frames -> %s:%d (node_id=%d, target=%d Hz)",
             CONFIG_RUVIEW_HOST_IP, CONFIG_RUVIEW_HOST_PORT,
             CONFIG_RUVIEW_NODE_ID, CONFIG_RUVIEW_TARGET_SAMPLE_HZ);

    rvcsi_packet_t pkt;
    while (1) {
        if (xQueueReceive(s_csi_queue, &pkt, pdMS_TO_TICKS(500)) == pdTRUE) {
            if (xEventGroupGetBits(s_wifi_events) & WIFI_CONNECTED_BIT) {
                size_t total_len = sizeof(rvcsi_header_t) + pkt.hdr.iq_len;
                sendto(sock, &pkt, total_len, 0, (struct sockaddr *)&dest, sizeof(dest));
            }
#if CONFIG_RUVIEW_SERIAL_CSV
            print_csv_frame(&pkt);
#endif
        }
    }
}

static void start_rx_node(void)
{
    s_wifi_events = xEventGroupCreate();
    s_csi_queue = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(rvcsi_packet_t));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL));

    wifi_config_t wifi_cfg = { 0 };
    strncpy((char *)wifi_cfg.sta.ssid, CONFIG_RUVIEW_WIFI_SSID, sizeof(wifi_cfg.sta.ssid) - 1);
    strncpy((char *)wifi_cfg.sta.password, CONFIG_RUVIEW_WIFI_PASSWORD, sizeof(wifi_cfg.sta.password) - 1);

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE)); // Disable modem sleep for steady CSI
    ESP_ERROR_CHECK(esp_wifi_start());

    // Initialize optional TX MAC filter before enabling CSI callback
    s_filter_mac_enabled = parse_mac_string(CONFIG_RUVIEW_FILTER_TX_MAC, s_filter_mac);
    if (s_filter_mac_enabled) {
        ESP_LOGI(TAG, "TX MAC filter active: %02x:%02x:%02x:%02x:%02x:%02x",
                 s_filter_mac[0], s_filter_mac[1], s_filter_mac[2],
                 s_filter_mac[3], s_filter_mac[4], s_filter_mac[5]);
    } else if (strlen(CONFIG_RUVIEW_FILTER_TX_MAC) > 0) {
        ESP_LOGW(TAG, "Invalid RUVIEW_FILTER_TX_MAC '%s', accepting all MACs", CONFIG_RUVIEW_FILTER_TX_MAC);
    }

    // Configure CSI capture (L-LTF + HT-LTF gives 56-64+ subcarriers on S3/C3)
    wifi_csi_config_t csi_cfg = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = true,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        .manu_scale = false,
        .shift = 0,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&csi_rx_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

#if CONFIG_RUVIEW_PROMISCUOUS_MODE
    // Enable promiscuous RX mode so airborne ESP-NOW broadcast frames trigger CSI reliably
    wifi_promiscuous_filter_t filt = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_DATA | WIFI_PROMIS_FILTER_MASK_MGMT,
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    ESP_LOGI(TAG, "Promiscuous mode enabled for CSI capture");
#endif

    xTaskCreate(udp_sender_task, "udp_sender", 4096, NULL, 5, NULL);
}

#else // CONFIG_RUVIEW_ROLE_TX_BEACON

static const uint8_t BROADCAST_MAC[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

static void start_tx_beacon(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_RUVIEW_WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));

    uint8_t self_mac[6] = {0};
    ESP_ERROR_CHECK(esp_wifi_get_mac(WIFI_IF_STA, self_mac));
    ESP_LOGI(TAG, "TX Beacon MAC: %02x:%02x:%02x:%02x:%02x:%02x",
             self_mac[0], self_mac[1], self_mac[2],
             self_mac[3], self_mac[4], self_mac[5]);

    ESP_ERROR_CHECK(esp_now_init());
    esp_now_peer_info_t peer = { 0 };
    memcpy(peer.peer_addr, BROADCAST_MAC, 6);
    peer.channel = CONFIG_RUVIEW_WIFI_CHANNEL;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    ESP_LOGI(TAG, "TX Beacon active on ch %d at %d Hz (node_id=%d)",
             CONFIG_RUVIEW_WIFI_CHANNEL, CONFIG_RUVIEW_TX_RATE_HZ, CONFIG_RUVIEW_NODE_ID);

    uint32_t seq = 0;
    uint8_t payload[12];
    const TickType_t delay_ticks = pdMS_TO_TICKS(1000 / CONFIG_RUVIEW_TX_RATE_HZ);

    while (1) {
        seq++;
        memcpy(payload, "RVTX", 4);
        payload[4] = (uint8_t)CONFIG_RUVIEW_NODE_ID;
        payload[5] = (uint8_t)CONFIG_RUVIEW_WIFI_CHANNEL;
        memcpy(payload + 6, &seq, 4);
        payload[10] = 0;
        payload[11] = 0;
        esp_now_send(BROADCAST_MAC, payload, sizeof(payload));
        vTaskDelay(delay_ticks > 0 ? delay_ticks : 1);
    }
}

#endif

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

#if CONFIG_RUVIEW_ROLE_RX_NODE
    start_rx_node();
#else
    start_tx_beacon();
#endif
}
