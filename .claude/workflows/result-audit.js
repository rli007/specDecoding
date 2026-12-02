export const meta = {
  name: 'result-audit',
  description: 'Independent audit of one result: recompute its headline numbers from the files and try to refute its conclusion through six lenses, then re-test every objection (read-only)',
  whenToUse: 'After an experiment and before CLAIMS.md is edited. args: {target: "research/<folder>" or "CLAIMS.md A12", depth: "full" for all six lenses}',
  phases: [
    { title: 'Extract', detail: 'list the claims the document makes and the files behind them' },
    { title: 'Refute', detail: 'independent checkers, one lens each (two by default, six with depth "full")' },
    { title: 'Confirm', detail: 'a second checker tries to overturn each objection' },
  ],
}

const A = args || {}
if (!A.target) throw new Error('args.target is required: a research folder or a CLAIMS.md section such as "CLAIMS.md A12"')

const RULES = `Working directory: /Users/rli7/Desktop/specDecoding. You are auditing a research result. You did not write it and you owe it nothing.
HARD RULES
- READ ONLY. Do not create, edit, move or delete any file.
- Do not run experiments, replays, compiles, tests that load a model, or Modal commands. Do not import torch. Allowed: ls, wc, head, sed -n, grep on named folders, and short Python that uses only the csv and json modules for arithmetic on small result files. You may run "python lab/check.py" and "python lab/price.py".
- Never search voyager_out/, scratch/ or run_logs/ wholesale. Open a specific file there only when a document names it.
- Say only what you verified in a file during this task. List every file you opened in files_opened. If you did not open something, do not speak for it.
- The project's rules for scoring are in lab/PROTOCOL.md (sections 3 and 5). Read them before you judge.`

const CLAIMS_SCHEMA = {
  type: 'object',
  properties: {
    document: { type: 'string' },
    claims: { type: 'array', items: { type: 'object', properties: {
      id: { type: 'string' }, statement: { type: 'string' }, numbers: { type: 'string' }, evidence_files: { type: 'string' },
      basis_as_stated: { type: 'string' }, tier_as_stated: { type: 'string' },
    }, required: ['id', 'statement', 'numbers', 'evidence_files', 'basis_as_stated', 'tier_as_stated'] } },
    scripts: { type: 'array', items: { type: 'string' } },
    result_files: { type: 'array', items: { type: 'string' } },
    files_opened: { type: 'array', items: { type: 'string' } },
  },
  required: ['document', 'claims', 'scripts', 'result_files', 'files_opened'],
}

const OBJECTION_SCHEMA = {
  type: 'object',
  properties: {
    objections: { type: 'array', items: { type: 'object', properties: {
      claim_id: { type: 'string' }, severity: { type: 'string', enum: ['high', 'medium', 'low'] },
      objection: { type: 'string' }, evidence: { type: 'string' }, fix: { type: 'string' },
    }, required: ['claim_id', 'severity', 'objection', 'evidence', 'fix'] } },
    checked_and_fine: { type: 'array', items: { type: 'string' } },
    files_opened: { type: 'array', items: { type: 'string' } },
  },
  required: ['objections', 'checked_and_fine', 'files_opened'],
}

const VERDICT_SCHEMA = {
  type: 'object',
  properties: { upheld: { type: 'boolean' }, reason: { type: 'string' }, files_opened: { type: 'array', items: { type: 'string' } } },
  required: ['upheld', 'reason', 'files_opened'],
}

const LENSES = [
  { key: 'recompute', ask: 'RECOMPUTE. For each claim, recompute every headline number from the result files (CSV or JSON), with arithmetic you show. Report any number that does not come out, any number with no file behind it, and any number that only appears in prose. Check that percentages and ratios follow from their inputs.' },
  { key: 'basis', ask: 'BASIS. Is every number labeled with model, precision, memory bandwidth, prompt set and evidence tier? Is the baseline scored on the same prompts, in the same script, as the method? Are numbers from different prompt sets, cost eras (August, September, November) or bandwidths compared with each other? Is the reference system (NF4 at 32 GB/s) the one that is led with?' },
  { key: 'leakage', ask: 'LEAKAGE. Read the scripts. Which prompts were used to fit, to select settings, and to report? Was any choice (model size, threshold, tree shape, stopping epoch, which variant to report) made on the prompts that the headline number is reported on? How many times were the test prompts scored? Is a result reported as the best of several tries?' },
  { key: 'price', ask: 'PRICE. Is the speedup computed through lab/price.py (or does it reproduce what lab/price.py gives)? Is every added pass, row, scorer, lookup and cache operation charged? Is the root or correction token counted exactly once in tokens per round? Is any price interpolated across the 1-row to 2-row boundary or taken from a row count that was never compiled without saying so?' },
  { key: 'overclaim', ask: 'OVERCLAIM. Compare the wording of the answer and of each claim with the tier of its evidence. Flag an oracle bound described as a gain, a projection described as a measurement, a lossy method described as lossless or without a quality score, a conclusion drawn from a handful of prompts without an interval, a failed or skipped run reported with a number, and limits that are missing.' },
  { key: 'prior-work', ask: 'PRIOR WORK. List every paper the document compares against or uses to claim novelty. Look each one up in lab/papers/ (the index is lab/LITERATURE.md). Flag any comparison or novelty statement that rests on a paper whose depth is below "read", any number attributed to a paper that the paper record does not carry with a location, and any paper cited with no record at all.' },
]

phase('Extract')
const extracted = await agent(`${RULES}

TASK: list what this result claims, so that others can check it. Target: ${A.target}
If the target is a folder, read its README.md fully and list the scripts and result files in the folder. If it is a CLAIMS.md section, read that section and the source documents it cites.
Return every distinct claim (a statement with numbers that someone could quote): an id (C1, C2, ...), the statement in one sentence, its numbers, the files it rests on, and the basis and evidence tier as the document states them (write "not stated" where it does not).`,
  { label: 'extract claims', phase: 'Extract', schema: CLAIMS_SCHEMA })
if (!extracted || !extracted.claims.length) return { target: A.target, error: 'no claims could be extracted', extracted }

phase('Refute')
const chosen = A.depth === 'full' ? LENSES : LENSES.filter(l => l.key === 'recompute' || l.key === 'overclaim')
if (A.depth !== 'full') log('Quick audit: recompute and overclaim only. Pass depth "full" for all six lenses.')
const claimsText = extracted.claims.map(c => `${c.id}. ${c.statement} | numbers: ${c.numbers} | files: ${c.evidence_files} | basis: ${c.basis_as_stated} | tier: ${c.tier_as_stated}`).join('\n')
const lensRuns = (await parallel(chosen.map(lens => () => agent(`${RULES}

TASK: try to refute a research result through one lens. Target: ${A.target}
Document: ${extracted.document}
Scripts: ${extracted.scripts.join(', ') || 'none listed'}
Result files: ${extracted.result_files.join(', ') || 'none listed'}

YOUR LENS: ${lens.ask}

CLAIMS
${claimsText}

Return one objection per problem you can show from the files: the claim id, a severity (high = the conclusion or a headline number is wrong or unsupported; medium = a number or label is misleading; low = a detail), the objection, the evidence (file and line, or the arithmetic), and the smallest fix. Do not raise an objection you cannot back with something you opened. In checked_and_fine list what you checked and found correct.`,
  { label: `lens: ${lens.key}`, phase: 'Refute', schema: OBJECTION_SCHEMA })
  .then(r => ({ lens: lens.key, ran: !!r, objections: r ? r.objections.map(o => ({ ...o, lens: lens.key })) : [], checked_and_fine: r ? r.checked_and_fine : [], files_opened: r ? r.files_opened : [] }))))).filter(Boolean)
const lensesFailed = chosen.map(l => l.key).filter(k => !lensRuns.find(x => x.lens === k && x.ran))
if (lensesFailed.length) log(`These lenses did not run, so their silence means nothing: ${lensesFailed.join(', ')}`)
const raised = lensRuns.flatMap(x => x.objections)

phase('Confirm')
const serious = raised.filter(o => o.severity !== 'low')
const claimOf = id => { const c = extracted.claims.find(x => x.id === id); return c ? `${c.id}. ${c.statement} | numbers: ${c.numbers} | files: ${c.evidence_files}` : id }
const judged = await parallel(serious.map(o => () => agent(`${RULES}

TASK: another auditor raised the objection below against a research result. Test it independently. Open the files yourself. If the objection is wrong, misreads the document, or cannot be reproduced from the files, it is not upheld. Uphold it only if you can reproduce the evidence.
Target: ${A.target}
Document: ${extracted.document}
Claim: ${claimOf(o.claim_id)}
Objection (${o.lens}, ${o.severity}): ${o.objection}
Evidence given: ${o.evidence}`,
  { label: `confirm: ${o.lens} ${o.claim_id}`, phase: 'Confirm', schema: VERDICT_SCHEMA }).then(v => ({ ...o, upheld: v ? v.upheld : null, confirm_note: v ? v.reason : 'the confirming agent returned nothing' }))))

const notConfirmed = serious.length - judged.filter(Boolean).length
const upheld = judged.filter(Boolean).filter(o => o.upheld !== false)
const dismissed = judged.filter(Boolean).filter(o => o.upheld === false)
log(`${raised.length} objections raised; ${upheld.length} upheld, ${dismissed.length} dismissed, ${raised.length - serious.length} minor`)
return {
  target: A.target, claims: extracted.claims, upheld, minor: raised.filter(o => o.severity === 'low'), dismissed,
  lenses_run: lensRuns.filter(x => x.ran).map(x => ({ lens: x.lens, checked_and_fine: x.checked_and_fine, files_opened: x.files_opened })),
  lenses_failed: lensesFailed, objections_not_retested: notConfirmed, incomplete: lensesFailed.length > 0 || notConfirmed > 0,
}
