# Unreleased: the product's names

Part of the [changelog](../../../CHANGELOG.md).

- Every text that names the product reads its names from `wisent-names.json`
  through `src/names.rs`, which `stado product name sync` renders from
  `src/names.rs.names-template`: the declared causes, remedies and entries of
  the failure catalogue, the model loader's refusals, the help text, the
  onboarding and telemetry messages, the request argument names, the reward
  scorer's `REWARD_BEARER` variable and the Stado integration token variable
  (both under the product's variable prefix), the state and workspace
  directories and the issue and documentation links. The binary reads them
  through the library (`ster::own_program!()`, `ster::names::PROGRAM`).
- The first-use journey is rendered from
  `src/cli/onboarding/first_use.json.names-template`, and the onboarding
  journey and the workspace lifecycle test read the names from the same file,
  so a rename reaches them with no edit.
- The shell tests source `tests/support/names.sh`, which reads `wisent-names.json`
  with jq: the state, data and configuration directories they inspect are
  named by `OWN_ID`, and the variables they set or unset for the binary
  (`REWARD_BEARER`, `STADO_INTEGRATION_TOKEN`) by `OWN_PREFIX`.
- The help a person reads names the product from the same file: every
  command, flag and value whose help says Ster or `ster <verb>` carries it as
  `#[command(about = concat!(..))]`, `#[arg(help = concat!(..))]` or
  `#[value(help = concat!(..))]` built from `ster::own_name!()`,
  `ster::own_program!()` and the variable prefix. The shell tests expect each
  refusal as the program writes it, through `tests/support/names.sh`: the name as
  `$OWN_NAME`, a command as `$OWN_PROGRAM <verb>`, the consumer id and the
  state, data and configuration directories as `$OWN_ID`, and the errors
  pages as `$OWN_OWNER_REPOSITORY`, which `tests/support/names.sh` now reads too.
