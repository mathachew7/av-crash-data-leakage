"""P3: record the SHA-256 of the frozen config and refuse to run if it changed."""
import sgo_lib as L

FROZEN_SHA = open(L.CODE / "CONFIG_SHA256.txt").read().split()[0]


def main():
    cfg = L.load_config()
    sha = L.config_sha256()
    L.write_json({"config_sha256": sha, "frozen_sha256": FROZEN_SHA, "match": sha == FROZEN_SHA,
                  "frozen_on": cfg["frozen_on"], "fields": len(cfg["fields"]),
                  "negative_control_fields": cfg["negative_control_fields"]}, "p3_config_freeze.json")
    if sha != FROZEN_SHA:
        raise SystemExit("config.json differs from the frozen SHA-256; list the change in results/STATUS.md")
    print("config frozen:", sha)


if __name__ == "__main__":
    main()
