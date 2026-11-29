import {createHash} from 'node:crypto';
import {catalog} from './catalog';
import {assess, type Selection} from './engine';

// This module runs at build time. The island receives only its starting view.
export const catalogJson = JSON.stringify(catalog);
export const catalogHash = createHash('sha256').update(catalogJson).digest('hex').slice(0, 16);
const selection: Selection = {
  device: 'm4-max-64gb', model: 'llama-3-1-8b', backend: 'ollama',
  quant: 'Q4_K_M', prompt: 512, context: 640,
};
const windows = [selection, {...selection, context: 8192}].map(config => ({
  defaultSelection: config, defaultResult: assess(catalog, config),
}));
// Prefer the shared window, then the measured legacy window, before estimating.
const startingView = windows.find(view => view.defaultResult.run) ?? windows[0];
export const calculatorProps = {
  catalogUrl: `/data/catalog.${catalogHash}.json`,
  ...startingView,
};
