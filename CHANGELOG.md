## [0.13.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.12.0...v0.13.0) (2026-12-17)

### Features

* **cli:** JSON log lines on stderr that carry the run's trace id ([b98838c](https://github.com/issamYahiaoui/llm-decide/commit/b98838cba6e61d89e50496ca55908a2f5d83a6f0))
* **obs:** Grafana dashboard provisioned into the obs compose profile ([70f3bf3](https://github.com/issamYahiaoui/llm-decide/commit/70f3bf3be60e4e960c27804dbaa7016ab0593dc9))

## [0.12.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.11.0...v0.12.0) (2026-12-16)

### Features

* **release:** publish to PyPI with trusted publishing when PYPI_PUBLISH is on ([b0012ce](https://github.com/issamYahiaoui/llm-decide/commit/b0012ce74959da9de8e3648f859e3b683b615553))

## [0.11.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.10.0...v0.11.0) (2026-12-15)

### Features

* agreement and Cohen's kappa between two question set versions ([46be9a8](https://github.com/issamYahiaoui/llm-decide/commit/46be9a8ea49619da25821760e25868419002f2c7))
* **cli:** llm-decide compare with a terminal summary and an HTML report ([f87d76f](https://github.com/issamYahiaoui/llm-decide/commit/f87d76f07eb23703085c8ea4e78c87a41038681d))

## [0.10.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.9.0...v0.10.0) (2026-12-14)

### Features

* **cli:** --budget-tokens and --progress for calibrate ([ed8399d](https://github.com/issamYahiaoui/llm-decide/commit/ed8399d60eebf1912ccffbed2990c58bc73f1aed))
* token budget and progress callback for decide_many ([381a307](https://github.com/issamYahiaoui/llm-decide/commit/381a307f7d7ce6aaf29b2169d2a13ebaa0d65ac5))

## [0.9.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.8.0...v0.9.0) (2026-12-11)

### Features

* **cli:** --cache DIR, --no-cache and LLM_DECIDE_CACHE_DIR ([b9f0935](https://github.com/issamYahiaoui/llm-decide/commit/b9f0935f5c884c901ced1173c4256087f96ffeb6))
* DiskCache stores decisions as JSON files written atomically ([d1bef9c](https://github.com/issamYahiaoui/llm-decide/commit/d1bef9c5c8d64bdd355f4a8a25fbd3b7ab30c7b6))
* optional decision cache keyed by prompt, model and question set ([c4e7e43](https://github.com/issamYahiaoui/llm-decide/commit/c4e7e43e80cd01c7467d2216c20108ce7e54fa65))

## [0.8.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.7.0...v0.8.0) (2026-12-10)

### Features

* pytest plugin with an assert_judged fixture for agent trajectories ([f35db1c](https://github.com/issamYahiaoui/llm-decide/commit/f35db1c2065e33a19b53d886d8146e3fbd7b6686))

## [0.7.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.6.0...v0.7.0) (2026-12-09)

### Features

* **cli:** --method likelihood ([afc6180](https://github.com/issamYahiaoui/llm-decide/commit/afc6180b023d855d41cdf1371655d029c9bfb855))
* label scorer over OpenAI-compatible completions with echoed logprobs ([508cabe](https://github.com/issamYahiaoui/llm-decide/commit/508cabe17b1adeb6abfa71671827f8031a783ecc))
* one_of takes up to 100 options and label likelihood distributions ([134baec](https://github.com/issamYahiaoui/llm-decide/commit/134baec0583cc504af265a93ab6040d5a2c3ae9c))
* score options by full label likelihood through a LabelScorer port ([b3415bf](https://github.com/issamYahiaoui/llm-decide/commit/b3415bf3106dbb162fab5e35ef4f6aa748e9ce40))

## [0.6.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.5.0...v0.6.0) (2026-12-08)

### Features

* **cli:** calibrate --fit-temperature and ask --calibrated ([d3e3693](https://github.com/issamYahiaoui/llm-decide/commit/d3e36939ca18aa5a32f5a618e074ad6e5c5996d2))
* fit a temperature that calibrates a judge's probabilities ([2f26042](https://github.com/issamYahiaoui/llm-decide/commit/2f260422956e29edeabbf7b5c20c711f55f335f5))

## [0.5.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.4.1...v0.5.0) (2026-12-07)

### Features

* record a real-model calibration run in the numbers table ([5664162](https://github.com/issamYahiaoui/llm-decide/commit/566416227018cdb30e0a5d4f3883c9e579bed703))

## [0.4.1](https://github.com/issamYahiaoui/llm-decide/compare/v0.4.0...v0.4.1) (2026-12-06)

### Bug Fixes

* take the shared stylesheet with the violet accent ([daa3d2f](https://github.com/issamYahiaoui/llm-decide/commit/daa3d2f6863ad8926d7f87db813e5715cfc94cd8))

## [0.4.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.3.0...v0.4.0) (2026-12-04)

### Features

* Anthropic Messages adapter on the sampling path, --provider anthropic ([2a78759](https://github.com/issamYahiaoui/llm-decide/commit/2a787593ad7534447c59e844330ce4c8598c2651))
* route the Anthropic SDK's own GenAI spans to the configured tracer ([fe5418b](https://github.com/issamYahiaoui/llm-decide/commit/fe5418be3e7168308d681ac243d43219289fcf2a))

### Bug Fixes

* refresh the shared stylesheet for stronger chip borders and a drawn select arrow ([db4a113](https://github.com/issamYahiaoui/llm-decide/commit/db4a113292a11bd997742861757c38fd7fe3b0e0))

## [0.3.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.2.0...v0.3.0) (2026-12-03)

### Features

* browser playground that runs llm-decide under Pyodide ([3c0e6fe](https://github.com/issamYahiaoui/llm-decide/commit/3c0e6fe8dd967115b8202343a3f86a249efe1c10))

## [0.2.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.1.0...v0.2.0) (2026-12-02)

### Features

* OpenTelemetry GenAI spans and calibration evaluation events ([706c272](https://github.com/issamYahiaoui/llm-decide/commit/706c2722ab7ab227585aa3d8deef12df56626c32))

## [0.1.0](https://github.com/issamYahiaoui/llm-decide/compare/v0.0.0...v0.1.0) (2026-12-02)

### Features

* benchmark and stats scripts that generate the README numbers ([2694320](https://github.com/issamYahiaoui/llm-decide/commit/2694320f216a66eca0fcf573f0bea84196bee8fc))
* calibration summary and self-contained HTML reliability report ([c2ca245](https://github.com/issamYahiaoui/llm-decide/commit/c2ca24507ddc3413396ff95bf7237e37906c000c))
* judge adapter for agent-trajectory-evals trajectories ([15a9419](https://github.com/issamYahiaoui/llm-decide/commit/15a9419ec1858936db2503866f52765244a1a4ed))
* llm-decide CLI with ask, calibrate and lock ([26faedf](https://github.com/issamYahiaoui/llm-decide/commit/26faedf4cc96a5e61acd8c238cf4dd2b486899ec))
* log-probability and sampling paths with bounded concurrency and typed failures ([706ae3f](https://github.com/issamYahiaoui/llm-decide/commit/706ae3f88f884668c48bb9a56c34d3caf4ff89a9))
* question types, provider port and deterministic fake ([63da0e1](https://github.com/issamYahiaoui/llm-decide/commit/63da0e198d4451a0c954b6abf39654a0fd81bda7))
* scripted fake answers from a JSON file and path-or-string loaders ([6dcf8e7](https://github.com/issamYahiaoui/llm-decide/commit/6dcf8e7b108db21ad6b778451a3cf349e3fa4048))
* static site for Cloudflare Workers with demo, video and calibration report ([7e016be](https://github.com/issamYahiaoui/llm-decide/commit/7e016bebaf07e356f5030ba5b08ffe851ff2e4f4))
* versioned question sets with a fingerprint lock ([b8e713c](https://github.com/issamYahiaoui/llm-decide/commit/b8e713c2649ad217a33b4d94ae2eac3577f26693))

### Bug Fixes

* create the stats output directory on a clean checkout ([cafcc4d](https://github.com/issamYahiaoui/llm-decide/commit/cafcc4d64e9b647379d57ee90c0e2b1b1ec93644))
* install the package non-editable so the runtime image can import it ([0d25de1](https://github.com/issamYahiaoui/llm-decide/commit/0d25de1afda63c83315f8dac2dbd5a309e90ee09))
* keep the reliability curve's axis title clear of tick labels ([4eb36ed](https://github.com/issamYahiaoui/llm-decide/commit/4eb36edf0ad3abb30f57616e4f4f3c7c79ec2b9f))
* match calibration fixtures before the fake script file ([309d1c0](https://github.com/issamYahiaoui/llm-decide/commit/309d1c0adf39a6e0797044c9463cf1d4ccb0497a))

# Changelog

All notable changes are listed here. Entries are written by semantic-release from the
conventional commits on `main`; do not edit them by hand.
