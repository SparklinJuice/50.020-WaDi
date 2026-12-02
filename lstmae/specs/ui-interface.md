# UI Interface: LSTM-AE outputs

The detector writes four files to `artifacts/lstm_ae_attack_informed/ui/`. To rebuild them, run `python export_ui_outputs.py --experiment lstm_ae_attack_informed`.

| File | What it contains | Use it for |
|---|---|---|
| `alerts.json` | A list of alerts | Alert list and alert detail page |
| `timeseries.parquet` | One row every 10 seconds | Charts |
| `sensor_metadata.json` | What each sensor is | Labels and tooltips |
| `model_summary.json` | Threshold and settings | An "about this model" panel |

## Alerts

Each alert has two parts:

- `llm_context`: what the detector saw. **Send only this part to the AI.**
- `ground_truth_overlay`: which real attack it matched. **Never send this part to the AI.** Show it only in an "evaluation mode", because it gives away the answer.

Severity is score divided by threshold. Anything above 1 is an alert.

## Charts

In `timeseries.parquet`, plot `actual__<sensor>` against `expected__<sensor>`. A big gap between the two lines means that sensor is behaving abnormally. Hide the `gt_label` column outside evaluation mode.

Valves show OPEN/CLOSED and pumps ON/OFF. These state names are our best guess at the dataset's codes.

## Example alert (shortened)

```json
{
  "alert_id": 3,
  "llm_context": {
    "start_timestamp": "2017-10-10 11:26:10",
    "duration_s": 860,
    "peak_severity": 2.02,
    "top_sensors": [
      {"tag": "2_LT_002_PV", "instrument_name": "level transmitter",
       "actual_at_peak": 20.0, "expected_at_peak": 67.8,
       "typical_range": [68.8, 81.7], "outside_typical_range": true}
    ],
    "actuator_changes": [{"timestamp": "...", "tag": "2_MV_201_STATUS", "from": "OPEN", "to": "CLOSED"}],
    "possible_sensor_fault": {"flag": false}
  },
  "ground_truth_overlay": {"matched_attacks": [{"attack": "A3", "description": "Stealthy attack to drain elevated reservoir ..."}]}
}
```
