import json, time, random
from datetime import datetime, timezone
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

TOPIC = "iot-telemetry"
DEVICES = ["sensor-01", "sensor-02", "sensor-03"]

def generate_v1_payload(device_id: str) -> dict:
    return {
        "device_id": device_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature": round(random.uniform(18.0, 35.0), 2),
        "humidity": round(random.uniform(30.0, 80.0), 2)
    }

def generate_v2_payload(device_id: str) -> dict:
    payload = generate_v1_payload(device_id)
    payload.update({
        "firmware_version": "2.1.0",
        "battery_level": round(random.uniform(10.0, 100.0), 1),
        "location": {
            "lat": round(random.uniform(20.0, 22.0), 4),
            "lon": round(random.uniform(78.0, 80.0), 4)
        },
        "signal_strength_dbm": random.randint(-95, -40)
    })
    return payload

def generate_corrupt_payload(device_id: str) -> dict:
    return {
        "device_id": device_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature": 999.99
    }

if __name__ == "__main__":
    print(f"Streaming IoT events to topic '{TOPIC}'...")
    step = 0
    try:
        while True:
            step += 1
            device = random.choice(DEVICES)
            if step % 15 == 0:
                event, tag = generate_corrupt_payload(device), "CORRUPT_DQ"
            elif step > 10:
                event, tag = generate_v2_payload(device), "V2_DRIFT"
            else:
                event, tag = generate_v1_payload(device), "V1_BASE"
            producer.send(TOPIC, value=event)
            print(f"[{tag}] Sent: {event}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping producer...")
    finally:
        producer.close()
