# Contents and redactions

The public distribution begins at the coded-answer and request-telemetry stage. The input files were constructed by explicitly selecting columns from the study tables. Each response is represented by a standardized choice (1–4 or blank), an item number, and scoring or recoding fields. The release includes the researchers’ coding of responses and no original provider text. Numerical outputs are retained at their original precision. The official booklets, image assets, question and option text, complete official answer keys, archived request and response payloads, model rationales, error messages, source file paths, and acquisition logs are omitted. Users who wish to inspect the examination material can obtain it separately from the Ministry of Health.

## Files with selected columns

### `data/all_210_responses_rescored.csv`

10,080 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `replicate`, `question_number`, `initial_parsed_answer`, `rescored_answer`, `recode_rule`, `has_image`, `is_reserve_original`, `included_in_official_200`, `official200_position`, `selection_reason`, `rescored_status`, `is_correct`, `is_blank`, `score`.

### `data/official_200_scored_items.csv`

9,600 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `replicate`, `question_number`, `initial_parsed_answer`, `rescored_answer`, `recode_rule`, `has_image`, `is_reserve_original`, `included_in_official_200`, `official200_position`, `selection_reason`, `rescored_status`, `is_correct`, `is_blank`, `score`.

### `data/reclassification_audit_all.csv`

55 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `replicate`, `question_number`, `initial_parsed_answer`, `rescored_answer`, `recode_rule`, `recovery_mode`, `included_in_official_200`, `is_correct`, `score`.

### `data/reclassification_audit_scored.csv`

54 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `replicate`, `question_number`, `initial_parsed_answer`, `rescored_answer`, `recode_rule`, `recovery_mode`, `included_in_official_200`, `is_correct`, `score`.

### `data/request_records.csv`

5,076 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `replicate`, `question_number`, `is_final_record`, `attempt_number`, `attempts_used_counter`, `final_attempt_latency_seconds`, `elapsed_including_retries_seconds`, `logged_latency_seconds`, `finish_reason`, `input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens`, `cached_input_tokens`, `cache_creation_input_tokens`.

### `data/run_manifest.csv`

24 records. Included columns are `condition_id`, `model`, `model_id`, `exam`, `strategy`, `raw_records`, `retained_request_records`, `minimum_attempts_from_counters_or_rows`, `logged_prespecified_complete`.

### `results/tables/api_configuration_index.csv`

24 records. Included columns are `condition_id`, `model`, `exam`, `strategy`, `temperature`, `top_p`, `generation_parameters_json`, `thinking_config_json`, `output_budget`, `whole_exam_rationale_observed`, `image_input`, `raw_provider_endpoints_json`, `workflow_note`.

`official200_position` identifies position among the 200 scored items. Some reserve items replaced invalidated items. The 210-position file includes unused reserve items and items excluded from official scoring. For estimates corresponding to the manuscript, use `official_200_scored_items.csv` or filter the 210-position file on `included_in_official_200`. A missing `score` is distinct from a zero. The two audit exports retain the authors’ coding decisions. Raw strings supporting text recovery are withheld.

`is_final_record` identifies the retained request. Total costs use the historical rates and assumptions in `config/api_prices.csv`. Fields with missing usage or latency retain their original missing values. Summed reasoning tokens are provider-reported counters. `api_configuration_index.csv` retains the historical generation parameters, response schemas and model configuration without model-generated text or embedded exam content.

## Scope of verification

The statistical tables and diagrams summarize study measurements. The preserved acquisition programs and the complete historical scoring and extraction program depend on external inputs. Historical raw-data validation logs are excluded. Scoring decisions can be traced through standardized answer and audit fields. Independent inspection of the original response wording, verification of original images, and reconstruction of the complete requests require source material outside the public distribution. Neither study API credentials nor a connection to a model provider are used to reproduce the summary analyses.

For this release, the standardized model response fields were checked across all answer positions. Their nonempty values were restricted to `1`, `2`, `3`, `4` and `blank`. Generation-configuration JSON fields were inspected for settings and schemas. A normalized-text comparison covered the scientific source code, documentation, scientific CSV fields and SVGs against both examination item files and the rationales in the study response table. The comparison found no shared eight-word examination sequences or nine-word rationale sequences (with at least six alphabetic tokens). It also checked complete shorter examination phrases of three to seven words and at least 26 characters. Short generic fragments can occur independently; the principal control is the explicit field selection above. All ten chart PNGs were independently regenerated from the statistical tables and matched pixel for pixel.

The 23 acquisition scripts were retained byte for byte from the reviewed snapshot. The full historical extraction and scoring program is likewise preserved in `source_scripts/analysis/historical_scoring.py`. The source files were parsed and checked for embedded image data, long binary or encoded payloads, common credentials, credential-bearing URLs, email addresses and user-specific filesystem paths. The endpoint URLs embedded in the code were ordinary public provider endpoints. The acquisition scripts contain the authors’ generic prompt wording and schema descriptions; questions, answer options and any images are loaded from external files when a request is constructed. Both Kimi FIR scripts preserve the historical reference to Clinical Physics.
