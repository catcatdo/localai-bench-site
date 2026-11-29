import type { Run } from "../lib/engine";

const outcomes = {
  ok: { label: "Successful", detail: "Completed the requested workload." },
  oom: { label: "Did not fit (OOM)", detail: "The runtime reported a memory allocation failure." },
  error: { label: "Run error", detail: "The run failed. Memory fit is unknown." },
};

export default function OutcomeBadge({ status }: { status: Run["status"] }) {
  const outcome = outcomes[status];
  return (
    <span class={`badge outcome-${status}`} title={outcome.detail}>
      {outcome.label}
    </span>
  );
}
