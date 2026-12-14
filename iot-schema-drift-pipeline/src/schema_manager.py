import json, logging
from pathlib import Path
from jsonschema import validate, ValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SchemaDriftMonitor")

class SchemaManager:
    def __init__(self, schema_dir: str = "schemas"):
        self.schemas = {}
        self.known_fields = set()
        self._load_schemas(schema_dir)

    def _load_schemas(self, schema_dir: str):
        for path in sorted(Path(schema_dir).glob("*.json")):
            with open(path, "r") as f:
                schema = json.load(f)
                self.schemas[path.stem] = schema
                self.known_fields.update(schema.get("properties", {}).keys())
        logger.info(f"Loaded schemas: {list(self.schemas.keys())}")

    def evaluate_record(self, raw_json: str) -> dict:
        try:
            record = json.loads(raw_json)
        except json.JSONDecodeError as e:
            logger.error(f"ALERT [DQ_FAILURE]: Malformed JSON payload - {e}")
            return {"is_valid": False, "error": "MALFORMED_JSON", "payload": raw_json}

        target_schema = (
            self.schemas.get("sensor_v2")
            if "firmware_version" in record
            else self.schemas.get("sensor_v1")
        )

        try:
            validate(instance=record, schema=target_schema)
        except ValidationError as e:
            logger.warning(f"ALERT [DQ_FAILURE]: {e.message} | Payload: {record}")
            return {"is_valid": False, "error": e.message, "payload": raw_json}

        incoming_fields = set(record.keys())
        drifted_fields = incoming_fields - self.known_fields
        if drifted_fields:
            logger.warning(
                f"ALERT [SCHEMA_DRIFT_DETECTED]: New fields {drifted_fields} "
                f"observed from device '{record.get('device_id')}'. Auto-evolving sink."
            )
            self.known_fields.update(drifted_fields)

        record["temperature_f"] = round((record["temperature"] * 9 / 5) + 32, 2)
        record.setdefault("firmware_version", "1.0.0")

        return {"is_valid": True, "error": None, "payload": json.dumps(record)}
