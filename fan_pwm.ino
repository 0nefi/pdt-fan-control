// ------------------------------------------------------------
// Fan PWM control for the part-cooling fan
// Receives F<0-255> over serial from ir_logger.py and drives the fan
// with 25 kHz PWM on pin 9. Fan off if no command for 1 s (watchdog).
// ------------------------------------------------------------

// --- Pins and settings ---
const uint8_t FAN_PWM_PIN = 9;          // Timer1 OC1A, 25 kHz
const uint8_t TACH_PIN = 2;
const uint8_t PULSES_PER_REV = 2;
const unsigned long TIMEOUT_MS = 1000;
const uint8_t FAILSAFE_PWM = 0;

// --- RPM controller (S command, not used in the thesis) ---
const float KP = 0.03;
const float KI = 0.10;
const unsigned long CONTROL_PERIOD_MS = 50;

// ------------------------------------------------------------
// Speed measurement (tachometer on pin 2)
// ------------------------------------------------------------
volatile unsigned long lastPulseUs = 0;
volatile unsigned long pulsePeriodUs = 0;

// Tachometer: time between pulses gives the speed
void tachISR() {
  unsigned long now = micros();
  unsigned long dt = now - lastPulseUs;
  if (dt > 1500) {
    pulsePeriodUs = dt;
    lastPulseUs = now;
  }
}

float readRpm() {
  noInterrupts();
  unsigned long period = pulsePeriodUs;
  unsigned long last = lastPulseUs;
  interrupts();
  if (period == 0 || micros() - last > 500000UL) return 0.0;
  return 60.0e6 / (float)(period * PULSES_PER_REV);
}

// ------------------------------------------------------------
// State
// ------------------------------------------------------------
bool rpmMode = false;
float targetRpm = 0;
float integral = 0;
float filteredRpm = 0;
uint8_t currentPwm = 0;
bool timedOut = true;
unsigned long lastCommandMs = 0;
unsigned long lastControlMs = 0;
char buf[16];
uint8_t bufLen = 0;

// ------------------------------------------------------------
// Fan output and serial commands
// ------------------------------------------------------------
// Sets the PWM duty cycle (0-255 -> 0-320)
void setFan(uint8_t pwm) {
  currentPwm = pwm;
  OCR1A = map(pwm, 0, 255, 0, 320);
}

void commandReceived() {
  lastCommandMs = millis();
  if (timedOut) {
    timedOut = false;
    Serial.println(F("RUNNING"));
  }
}

// F<pwm>: set PWM, S<rpm>: hold speed, ?: status
void handleCommand(const char *cmd) {
  if (cmd[0] == 'F' || cmd[0] == 'f') {
    rpmMode = false;
    setFan((uint8_t)constrain(atol(cmd + 1), 0, 255));
    commandReceived();
  } else if (cmd[0] == 'S' || cmd[0] == 's') {
    float newTarget = constrain(atol(cmd + 1), 0, 20000);
    if (!rpmMode) integral = currentPwm;
    rpmMode = true;
    targetRpm = newTarget;
    commandReceived();
  } else if (cmd[0] == '?') {
    Serial.print(rpmMode ? F("mode=RPM") : F("mode=PWM"));
    Serial.print(F(" pwm="));    Serial.print(currentPwm);
    Serial.print(F(" rpm="));    Serial.print(filteredRpm, 0);
    Serial.print(F(" target=")); Serial.print(targetRpm, 0);
    Serial.print(F(" timeout="));Serial.println(timedOut ? F("yes") : F("no"));
  } else if (cmd[0] != '\0') {
    Serial.print(F("UNKNOWN: "));
    Serial.println(cmd);
  }
}

// ------------------------------------------------------------
// Setup
// ------------------------------------------------------------
void setup() {
  pinMode(FAN_PWM_PIN, OUTPUT);
  // Timer1 phase-correct PWM, TOP = 320 -> 16 MHz / (2 * 320) = 25 kHz
  TCCR1A = _BV(COM1A1) | _BV(WGM11);
  TCCR1B = _BV(WGM13) | _BV(CS10);
  ICR1 = 320;
  setFan(0);

  // --- Tachometer interrupt ---
  pinMode(TACH_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(TACH_PIN), tachISR, FALLING);

  Serial.begin(115200);
  Serial.println(F("READY"));
}

// ------------------------------------------------------------
// Main loop
// ------------------------------------------------------------
void loop() {
  // --- Read serial commands ---
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n') {
      buf[bufLen] = '\0';
      handleCommand(buf);
      bufLen = 0;
    } else if (c != '\r') {
      if (bufLen < sizeof(buf) - 1) buf[bufLen++] = c;
      else bufLen = 0;
    }
  }

  unsigned long now = millis();

  // --- RPM control every 50 ms ---
  if (now - lastControlMs >= CONTROL_PERIOD_MS) {
    float dt = (now - lastControlMs) / 1000.0;
    lastControlMs = now;
    filteredRpm = 0.7 * filteredRpm + 0.3 * readRpm();

    if (rpmMode && !timedOut) {
      float error = targetRpm - filteredRpm;
      float p = KP * error;
      float newIntegral = integral + KI * error * dt;
      float u = p + newIntegral;
      if ((u >= 0 && u <= 255) || (u > 255 && error < 0) || (u < 0 && error > 0)) {
        integral = constrain(newIntegral, 0, 255);
      }
      setFan((uint8_t)constrain(p + integral, 0, 255));
    }
  }

  // --- Watchdog: fan off without commands ---
  if (!timedOut && now - lastCommandMs > TIMEOUT_MS) {
    timedOut = true;
    rpmMode = false;
    setFan(FAILSAFE_PWM);
    Serial.println(F("TIMEOUT -> failsafe"));
  }
}
