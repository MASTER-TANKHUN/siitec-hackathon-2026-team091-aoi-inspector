// sorter_v2: serial-controlled sorting servo (Arduino UNO / Nano, AVR).
// Protocol (same as hw/protocol.py, 115200 baud, one line per frame):
//   host -> board : <seq>:<CMD>[:<arg>]*<CS>\n     CS = XOR of chars before '*', 2 hex digits
//   board -> host : ACK:<seq>:<info>*<CS>  |  NAK:<seq>:<reason>*<CS>  |  READY:<fw>*<CS>  |  EVT:<what>*<CS>
// Commands: PING PASS REJECT REVIEW HOME STATUS ANGLE:<0-180>
// Safety:
//   - a repeated seq gets the same reply again and does NOT move the servo twice (host retries are safe)
//   - PASS/REJECT/REVIEW move, hold HOLD_MS, then return home, without delay(); new moves while busy -> NAK BUSY
//   - no valid frame for WATCHDOG_MS while away from home -> go home + EVT:WATCHDOG
//   - AVR hardware watchdog (1 s), fed in one place in loop()
//   - fixed 48-byte line buffer, overflow -> NAK OVERFLOW; no String (no heap fragmentation)
// Wiring (SG90): brown = GND, red = 5V (external 5V for bigger servos, common GND), orange = D9.
#include <Servo.h>
#include <avr/wdt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

constexpr uint8_t SERVO_PIN = 9;
constexpr uint8_t LED_PIN = LED_BUILTIN;
constexpr uint8_t HOME_ANGLE = 90, PASS_ANGLE = 90, REJECT_ANGLE = 150, REVIEW_ANGLE = 30;
constexpr unsigned long HOLD_MS = 600;
constexpr unsigned long WATCHDOG_MS = 5000;
constexpr uint8_t LINE_MAX = 48;
const char FW[] = "sorter-v2";

Servo servo;
char line[LINE_MAX];
uint8_t lineLen = 0;
bool overflow = false;
uint8_t angle = HOME_ANGLE;
bool busy = false;
unsigned long busySince = 0;
unsigned long lastRx = 0;
int lastSeq = -1;                 // -1 = none yet
char lastReply[40] = "";

uint8_t xorSum(const char* s, size_t n) {
  uint8_t x = 0;
  for (size_t i = 0; i < n; i++) x ^= static_cast<uint8_t>(s[i]);
  return x;
}

// writes "<body>*<CS>\n"; remembers it when keep is true (for duplicate seq)
void sendFrame(const char* body, bool keep) {
  char out[48];
  int n = snprintf(out, sizeof(out), "%s*%02X\n", body, xorSum(body, strlen(body)));
  if (n <= 0 || n >= static_cast<int>(sizeof(out))) return;
  Serial.print(out);
  if (keep) {
    strncpy(lastReply, out, sizeof(lastReply) - 1);
    lastReply[sizeof(lastReply) - 1] = '\0';
  }
}

void reply(const char* kind, int seq, const char* info, bool keep) {
  char body[40];
  snprintf(body, sizeof(body), "%s:%d:%s", kind, seq, info);
  sendFrame(body, keep);
}

void moveTo(uint8_t a) {
  angle = a;
  servo.write(a);
}

bool parseUInt(const char* s, long maxv, long* out) {       // ASCII digits only, 1-3 chars
  size_t n = strlen(s);
  if (n == 0 || n > 3) return false;
  for (size_t i = 0; i < n; i++) if (s[i] < '0' || s[i] > '9') return false;
  long v = atol(s);
  if (v > maxv) return false;
  *out = v;
  return true;
}

void handleLine(char* s) {
  char* star = strrchr(s, '*');
  // seq for the NAK, best effort
  long seq = 0;
  char seqBuf[4] = {0};
  for (uint8_t i = 0; i < 3 && s[i] >= '0' && s[i] <= '9'; i++) seqBuf[i] = s[i];
  if (seqBuf[0]) seq = atol(seqBuf) > 255 ? 0 : atol(seqBuf);

  if (!star || strlen(star + 1) != 2) { reply("NAK", seq, "BADCS", false); return; }
  char hex[3] = {star[1], star[2], 0};
  uint8_t want = static_cast<uint8_t>(strtoul(hex, nullptr, 16));
  *star = '\0';
  if (xorSum(s, strlen(s)) != want) { reply("NAK", seq, "BADCS", false); return; }
  lastRx = millis();

  char* tok = strtok(s, ":");
  long seqv;
  if (!tok || !parseUInt(tok, 255, &seqv)) { reply("NAK", 0, "BADCMD", false); return; }
  if (seqv == lastSeq && lastReply[0]) { Serial.print(lastReply); return; }   // retry: same answer, no move

  char* cmd = strtok(nullptr, ":");
  char* arg = strtok(nullptr, ":");
  if (!cmd) { reply("NAK", seqv, "BADCMD", false); return; }
  bool isMove = !strcmp(cmd, "PASS") || !strcmp(cmd, "REJECT") || !strcmp(cmd, "REVIEW") ||
                !strcmp(cmd, "HOME") || !strcmp(cmd, "ANGLE");
  if (isMove && busy) { reply("NAK", seqv, "BUSY", false); return; }        // not remembered: the retry runs

  char info[24];
  if (!strcmp(cmd, "PING")) {
    strcpy(info, "PONG");
  } else if (!strcmp(cmd, "STATUS")) {
    snprintf(info, sizeof(info), "STATUS:%s:%u", busy ? "BUSY" : "IDLE", angle);
  } else if (!strcmp(cmd, "ANGLE")) {
    long a;
    if (!arg || !parseUInt(arg, 180, &a)) { reply("NAK", seqv, "BADARG", false); return; }
    moveTo(static_cast<uint8_t>(a));
    snprintf(info, sizeof(info), "ANGLE:%ld", a);
  } else if (!strcmp(cmd, "HOME")) {
    busy = false;
    moveTo(HOME_ANGLE);
    strcpy(info, "HOME");
  } else if (!strcmp(cmd, "PASS") || !strcmp(cmd, "REJECT") || !strcmp(cmd, "REVIEW")) {
    uint8_t target = !strcmp(cmd, "PASS") ? PASS_ANGLE : (!strcmp(cmd, "REJECT") ? REJECT_ANGLE : REVIEW_ANGLE);
    moveTo(target);
    busy = true;
    busySince = millis();
    digitalWrite(LED_PIN, strcmp(cmd, "PASS") ? HIGH : LOW);
    strncpy(info, cmd, sizeof(info) - 1);
    info[sizeof(info) - 1] = '\0';
  } else {
    reply("NAK", seqv, "BADCMD", false);
    return;
  }
  lastSeq = static_cast<int>(seqv);
  reply("ACK", seqv, info, true);
}

void setup() {
  wdt_disable();
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  servo.attach(SERVO_PIN);
  moveTo(HOME_ANGLE);
  lastRx = millis();
  wdt_enable(WDTO_1S);
  char body[24];
  snprintf(body, sizeof(body), "READY:%s", FW);
  sendFrame(body, false);
}

void loop() {
  wdt_reset();                                        // the only feed point

  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      if (overflow) reply("NAK", 0, "OVERFLOW", false);
      else if (lineLen > 0) { line[lineLen] = '\0'; handleLine(line); }
      lineLen = 0;
      overflow = false;
    } else if (lineLen < LINE_MAX - 1) {
      line[lineLen++] = c;
    } else {
      overflow = true;                                // drop the rest of this line
    }
  }

  unsigned long now = millis();                       // unsigned subtraction is safe across millis() wrap
  if (busy && now - busySince >= HOLD_MS) {
    busy = false;
    moveTo(HOME_ANGLE);
    digitalWrite(LED_PIN, LOW);
  }
  if (!busy && angle != HOME_ANGLE && now - lastRx > WATCHDOG_MS) {
    moveTo(HOME_ANGLE);
    sendFrame("EVT:WATCHDOG", false);
  }
}
