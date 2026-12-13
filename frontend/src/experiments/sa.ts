import type { ScientificConfiguration } from '../contracts.ts';

export const saDefaults = {
  initial_temperature: 1.0,
  cooling_factor: 0.999,
  minimum_temperature: 1e-12,
  cost_check_interval: 1024,
  proposals: 10000,
  proposalLimit: true,
  time_check_interval_proposals: 256,
  chains: 'chain-1',
};
export type SaFields = typeof saDefaults;

export function validSaFields(value: unknown): value is SaFields {
  if (!value || typeof value !== 'object') return false;
  const v = value as SaFields;
  return (
    Object.keys(v).length === Object.keys(saDefaults).length &&
    Number.isFinite(v.initial_temperature) &&
    v.initial_temperature > 0 &&
    Number.isFinite(v.cooling_factor) &&
    v.cooling_factor > 0 &&
    v.cooling_factor <= 1 &&
    Number.isFinite(v.minimum_temperature) &&
    v.minimum_temperature > 0 &&
    v.minimum_temperature <= v.initial_temperature &&
    Number.isSafeInteger(v.cost_check_interval) &&
    v.cost_check_interval >= 1 &&
    Number.isSafeInteger(v.proposals) &&
    v.proposals >= 0 &&
    Number.isSafeInteger(v.time_check_interval_proposals) &&
    v.time_check_interval_proposals >= 1 &&
    typeof v.proposalLimit === 'boolean' &&
    typeof v.chains === 'string' &&
    v.chains.length <= 16511
  );
}

export function saWork(fields: SaFields, seconds: number | null, maxChains: number) {
  if (!validSaFields(fields))
    throw new Error('Invalid SA temperatures, cooling factor, proposal count, or check interval.');
  const { chains, proposalLimit, proposals, time_check_interval_proposals, ...parameters } = fields;
  const ids = chains.split(',').map((id) => id.trim());
  if (
    ids.length > maxChains ||
    new Set(ids).size !== ids.length ||
    ids.some((id) => !/^[A-Za-z0-9_-]{1,128}$/.test(id))
  )
    throw new Error(
      'Supply distinct, ordered chain IDs using letters, digits, underscores or hyphens, within the advertised limit.',
    );
  if (!proposalLimit && seconds === null)
    throw new Error('SA requires a proposal limit, a time limit, or both.');
  return {
    parameters,
    logical_search_ids: ids,
    budget: {
      ...(proposalLimit ? { max_proposals: proposals } : {}),
      ...(seconds === null ? {} : { time_limit_s: seconds, time_check_interval_proposals }),
    },
  };
}

export function restoreSa(config: ScientificConfiguration): SaFields {
  return {
    ...saDefaults,
    ...config.parameters,
    proposalLimit: config.budget.max_proposals !== undefined,
    proposals: Number(config.budget.max_proposals ?? saDefaults.proposals),
    time_check_interval_proposals: Number(
      config.budget.time_check_interval_proposals ?? saDefaults.time_check_interval_proposals,
    ),
    chains: config.logical_search_ids!.join(','),
  };
}
