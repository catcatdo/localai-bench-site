# Public benchmark reference
English locale and UTC dates are canonical. No account or durable user data is collected by the calculator.

| Capability | Owner | Contract | Verification |
| --- | --- | --- | --- |
| Select/Listbox | src/components/Field.tsx | Native platform popup, visible label, one selection, keyboard and touch | Calculator browser flow |
| Form | Calculator.tsx | Recompute locally on change and share via query string | Calculator engine and browser checks |
| Table | DataTable.tsx | Native table with stable URL filters and keyboard sorting | Data browser flow |
| Scrollbar | global.css | Global color tokens and forced-color fallback | Narrow viewport |
| Provenance | engine.ts | Require device, model, quant, backend, context, prompt, generation, and batch to match | Engine regression tests |
