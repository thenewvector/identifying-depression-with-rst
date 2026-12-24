# Exploratory Cross-Model Analysis of RST Relation Families

## The Purpose of the Project and Qualitative Exploration of RST Trees

The broader purpose of the project is to investigate whether discourse features automatically derived from Rhetorical Structure Theory (RST) parsing are associated with depression-group membership and whether they may contribute to distinguishing essays written by participants in the groups labeled as depressed and healthy.

The documents were parsed using versions `3.2.0` and `3.2.1` of the `isanlp_rst` library and the `tchewik/isanlp_rst_v3` model checkpoint. Two model variants were used:

1. **`rstreebank`**, a Russian-language variant trained on Russian RRT data (`rus.rst.rrt`), derived from the RuRSTreebank annotation framework.
2. **`gumrrg`**, a bilingual English–Russian variant trained jointly on English GUM (`eng.erst.gum`) and Russian RRG (`rus.rst.rrg`) data.

The model variants and their training data are described in the [IsaNLP RST documentation](https://github.com/tchewik/isanlp_rst) and by [Chistova (2024)](https://aclanthology.org/2024.findings-acl.577/). In the project pipeline (available in this repository), the required variant was selected using the `MODEL_VERSION` parameter and initialized with `rst.init_parser(version=MODEL_VERSION, cuda=0)` in the [project notebook](../notebooks/02_parsing_with_rst.ipynb).

The [parsing code](https://github.com/thenewvector/identifying-depression-with-rst/blob/main/src/discourse/rst.py) normalizes Unicode, selected whitespace, line endings, dashes, hyphens and ellipses before passing the whole essay to the parser. The dash and hyphen spacing addressed occasional character-offset errors observed in the parser output. Near unspaced dashes or hyphens, the returned text of an elementary discourse unit (EDU) could begin or end mid-word. Before parsing with either variant, em dashes, en dashes, and minus signs were replaced with a spaced hyphen-minus and spaces around keyboard hyphens between word characters, including within hyphenated words, were inserted. This measure seemed to have fixed the offset issue as the text of all the inspected spans did not exhibit these offset errors after normalization was applied.

For readability, the outputs of the `rstreebank` variant are referred to below as **RRT-derived trees**, while the outputs of the `gumrrg` variant are referred to as **RRG-derived trees**.

The corpus contains 557 Russian essays. The analysis uses the group labels supplied with the corpus: 110 are marked as "depressed", while 447 are marked as "healthy". Each essay was written by a different person, and everyone wrote on the same topic, "Myself, others, world" (see [Nikitina et al., 2025](https://doi.org/10.22363/2313-1683-2025-22-1-123-143) for details).

Every document was parsed with both model variants, producing two matched sets of 557 RST trees. Each document therefore has an RRT-derived tree and an RRG-derived tree that can be compared directly. Because the variants were trained on different discourse treebanks and use different relation inventories and learned segmentation and attachment patterns, they may produce different EDU boundaries, rhetorical relations, nuclearity assignments, and hierarchical structures for the same document. Consequently, corpus-level distributions of the resulting RST features may also differ between the two model variants.

_The narrower purpose of the methods described in this document specifically_ is to investigate what selected relation-share features represent linguistically, how consistently comparable discourse phenomena are represented across the two model variants, and which differences in segmentation, relation labeling, nuclearity, and attachment account for divergences between their outputs.

More specifically, this stage provides a targeted qualitative _audit_ of relation-share features that showed statistically significant group differences, together with their proposed cross-variant counterparts. The audit assesses whether the observed quantitative patterns are supported by _plausible_ discourse analyses or appear to be driven substantially by segmentation errors, questionable relation assignments, or other parser artifacts. It is therefore intended _to qualify and interpret the statistical findings to assess the reliability with which said findings can be treated as evidence of group-level discourse tendencies_ in texts produced by participants in the depressed and healthy control groups.

This stage is not a comprehensive evaluation of parser reliability, nor does it aim to manually validate or reannotate every tree in the corpus. The conclusions resulting from this stage of the project are limited to _the selected relation families_ and _purposively sampled documents_ examined.

## Selecting a Relation Family for Exploration

Each _round_ of exploration begins by selecting a relation-share feature as the primary object of qualitative analysis for the round. Candidates are identified from the results of the Mann–Whitney U tests, with priority given to features whose group differences remain statistically significant after Benjamini–Hochberg false-discovery-rate correction at the 5% level. Cliff’s delta is treated separately as a measure of effect size: its absolute magnitude helps determine which statistically significant features should be investigated[^1].

The model variant that produced the selected feature is designated the `index variant` for that round of analysis, and the selected relation is designated the `index target`. The other model variant is designated the `comparison variant`.

If the `index target` has a _relatively clear_ functional counterpart in the relation inventory of the comparison variant, that relation is designated the `comparison target`. Because the two relation inventories (RRT and RRG) do not align one-to-one and because the parsers tend to produce different trees for one and the same text, other relations may also cover parts of the same "functional discourse space" and/or be assigned in place of the index target in the tree produced by the comparison variant. These are recorded as `alternative counterpart labels`, and the list may be updated as relevant trees are examined. Alternative counterpart labels are treated as possible functional correspondences and/or _plausible_ alternative interpretations in particular contexts, not as exact equivalents of the index target.

If no `comparison target` can reasonably be established, the comparison target is assigned `none`. Only alternative counterpart labels are then used, and cross-model difference sampling (see below) is skipped.

The index target, comparison target, and alternative counterpart labels are examined together to formulate a broader interpretation of the discourse phenomenon represented by the relation family. This interpretation is subsequently used to assess what the quantitative group difference may represent linguistically. Any resulting claims concern group-level discourse tendencies and are made cautiously, given the purposive and limited nature of the qualitative sample.

Initial judgments about counterpart relations are based on the available descriptions of the relation inventories, the annotation guidelines _associated with_ the parser’s training corpora, and a preliminary comparison of the two inventories. These judgments remain provisional and may be revised when the examination of individual trees reveals additional functional correspondences.

For each round, four components are therefore defined:

- the `index target`;
- the `comparison target`, where a sufficiently clear counterpart can be identified;
- the `alternative counterpart labels`;
- the broader interpreted "discourse phenomenon".

This approach is illustrated by the RRG-derived `causal` relation in Table 1 and the RRT-derived `Solutionhood` relation in Table 2.

|Component|Causal example|
|---|---|
|Index target|RRG `causal`|
|Comparison target|RRT `Cause-effect`|
|Alternative counterpart labels|`Evidence`, `Joint`, `Elaboration`|
|Interpreted discourse phenomenon|causal organization|

_Table 1. Target mapping for RRG-derived `causal`._

| Component                        | Solutionhood example                                                                     |
| -------------------------------- | ---------------------------------------------------------------------------------------- |
| Index target                     | RRT `Solutionhood`                                                                       |
| Comparison target                | RRG `topic`                                                                              |
| Alternative counterpart labels   | e.g., `elaboration`, `evaluation`, `joint`, `restatement`, `organization`, `explanation` |
| Interpreted discourse phenomenon | question/problem–response organization                                                   |

_Table 2. Target mapping for RRT-derived `Solutionhood`._

## The Overall Logic of the Exploration

After the index target and — if applicable — the comparison target have been identified, the procedure follows a fixed set of steps combining distributional comparison with _targeted qualitative tree inspection_.

The analysis is conducted at the three following levels:

1. **Macro level:** How does the relation behave across the corpus?
2. **Document level:** What kinds of documents produce the pattern?
3. **Node level:** What parser decisions create the difference?

## Corpus-Wide Pattern Exploration

For each target-relation feature, the distribution of document-level relation shares in the depressed and healthy control groups is examined using an empirical cumulative distribution function (ECDF) plot and a descriptive comparison table.

At each relation-share value, the ECDF shows the proportion of documents with values less than or equal to that value. Comparing the two curves helps assess whether the observed group difference extends across much of the distribution or is concentrated around zero or in the upper tail. It also makes differences in distributional shape, overlap, and crossings between the curves visible. This inspection is descriptive and complements the statistical tests [reported](../reports) separately.

The comparison table records the number of documents in each group (`n_documents`) and the following measures:

- `present_pct`: Percentage of documents containing at least one parser-assigned instance of the target relation.
- `zero_pct`: Percentage of documents containing no parser-assigned instances of the target relation.
- `median_all`: Median relation share across all documents in the group, including zero-valued documents.
- `median_when_present`: Median relation share among documents containing at least one instance of the target relation.
- `p90`: The 90th percentile of relation shares across all documents in the group, including zeros, providing a reference point for the upper tail.
- `max`: The highest observed relation share in the group.

Together, these summaries help distinguish between differences in **occurrence** — whether the parser assigns the relation at all — and differences in **shares when present**, meaning the target relation’s share of all counted relations in the essays that contain it. (The Mann–Whitney test of the previous — statistical — stage uses the full distribution, including zeros, which was deemed sufficient for the purposes of that stage. The occurrence percentages and summaries for essays with a positive share describe two aspects of that distribution.)

Four broad _descriptive_ patterns guide the subsequent qualitative inquiry.

### Pattern A: Primarily an Occurrence Difference

The target relation occurs in a larger proportion of group A documents than group B documents, while relation shares among documents where it occurs appear broadly comparable.

The primary qualitative question may therefore be:

> What could account for a smaller share of group B documents containing the feature in question?

### Pattern B: Similar Occurrence, Different Shares When Present

The target relation occurs in similar proportions of documents in both groups, but its share among documents where it occurs tends to be higher in group A.

The primary qualitative question may therefore be:

> What discourse structures or parser decisions could account for the larger target-relation shares in group A?

### Pattern C: Both Occurrence and Shares When Present Differ

The target relation occurs in a larger proportion of group A documents and, among documents where it occurs, tends to occupy a larger share of the counted relations.

The primary qualitative question may therefore be:

> What could account for the target relation being both more widespread and proportionally more frequent in group A?

### Pattern D: Similar Occurrence and Central Tendency, but Different Distributional Shape or Upper Tails

The target relation occurs in a similar proportion of group A and group B documents and medians are similar, but the overall shape of the distribution or its upper tail differs.

The primary qualitative question may therefore be:

> What kinds of documents or parser decisions could account for the difference in shape or in the upper tail?

In each case, the qualitative analysis considers both the discourse itself and how the parser represents it (in an RST-tree). These patterns are interpretive guides rather than an exhaustive classification: occurrence and shares when present may differ in opposite directions, or differences may be confined to particular parts of the distribution. Such cases are described without forcing them into one of the four patterns.

## Sampling Procedure

Qualitative exploration uses purposive sampling of documents whose paired model outputs can help explain the selected relation-share feature. Three complementary samples are considered for each relation family:

- **Sample A:** upper-tail cases;
- **Sample B:** typical non-zero cases;
- **Sample C:** cases with the largest differences between model variants, _where a defensible comparison target is available_.

The sampling and coding instructions below describe the current protocol, which developed during exploration. The sample sizes are starting points for a round. The corresponding relation-family reports identify the documents actually inspected and explain any departures from these targets. A document may serve more than one sampling role, in which case its existing analysis is reused.

### Comparative Tables

Each candidate row identifies one essay. For each variant it gives the number of assignments of the designated target label and the total number of counted relations in that essay’s tree. Their ratio is the target-relation share.

$$
p_{i,m}=\frac{c_{i,m}}{T_{i,m}}
$$

Here $i$ identifies the essay and $m$ the model variant. The numerator $c_{i,m}$ counts nodes with the target label. The denominator $T_{i,m}$ counts all labeled internal nodes, including a labeled root and any `same-unit` relations. Each such node connects two spans and contributes one count, regardless of how much text those spans cover. The EDUs at the tips of the branches are excluded. When the tree contains at least one counted relation, an absent target has a share of zero. The extractor skips records without a returned tree.

_Where a comparison target is available_, the table also reports the difference between the two shares. To maintain consistency throughout the analysis and between the different analysis tables, this difference is calculated in a fixed direction.

$$
D_i = p_{i,\mathrm{RRT}} - p_{i,\mathrm{RRG}}
$$

A positive $D_i$ means the RRT target has the larger share in that essay. A negative value means the RRG target has the larger share. This holds when RRG supplies the index target, as in the comparison[^2] of RRG `causal` with RRT `Cause-effect`. Only the designated target label for each variant enters the calculation. Other labels encountered in the same passages inform the qualitative interpretation.

Table 3 below illustrates an upper-tail candidate list for RRT `Solutionhood` in the control group. Each model column gives the target count, total relation count, and resulting share. Values are rounded for display.

| Document | RRT `Solutionhood` |  RRG `topic` | $D_i$: RRT − RRG |
| -------- | -----------------: | -----------: | ---------------: |
| doc-551  |      12/62 = 0.194 | 6/67 = 0.090 |           +0.104 |
| doc-371  |       8/44 = 0.182 | 3/52 = 0.058 |           +0.124 |
| doc-274  |       7/41 = 0.171 | 2/46 = 0.043 |           +0.127 |
| doc-193  |       7/42 = 0.167 | 3/54 = 0.056 |           +0.111 |
| doc-427  |      13/84 = 0.155 | 7/89 = 0.079 |           +0.076 |

_Table 3. Upper-tail candidates for RRT `Solutionhood` in the control group._

Candidate tables may include more documents than are ultimately inspected, allowing selected cases to be viewed alongside nearby documents in the relevant ranking. (For example, the [report on Solutionhood](https://github.com/thenewvector/identifying-depression-with-rst/blob/main/reports/preliminary-report-solutionhood-topic-depr-rst.md) identifies doc-551 and doc-371 as the control essays inspected for Sample A.)

### Sample A: Upper-Tail Cases

Documents containing the index target are ranked separately within the control and depressed groups by their index-target share, in descending order.

The two highest-ranking documents in each group are inspected initially. A third may be added when _preliminary_ comparison or inspection suggests a materially different model profile or a potentially new disagreement mechanism.

This sample addresses the following questions:

- What produces a high target-relation share in each group?
- Do similarly high shares correspond to similar discourse organization across the groups?
- How does the comparison model represent the relevant passages?

High shares provide a starting point for inspection. Their linguistic interpretation depends on the actual relations, spans, and hierarchical structures found in the paired trees.

### Sample B: Typical Non-Zero Cases

One document is selected from each group near the median index-target share among documents in that group _where the target occurs_. Selection uses the smallest absolute distance from this non-zero median.

Where several documents are equally close and a defensible comparison target is available, preference is given to the document with the smallest absolute cross-model difference $|D_i|$. (In other words, the essay whose index-target share and comparison-target share are closest together is chosen.) Any remaining tie is resolved by a recorded choice.

This sample examines, as it were, an “ordinary realization” of the feature among documents containing it, helping to balance interpretations drawn from upper-tail cases. In other words, “typical” refers to the index-target share within the _non-zero subset_.

### Sample C: Largest Cross-Model Differences

This sample is used _only where a theoretically defensible comparison target can be identified_.

Documents are ranked across both diagnostic groups, separately for positive and negative $D_i$. The document with the largest positive difference and the document with the most negative difference are inspected first, where such cases exist.

Additional cases in either direction may be inspected to understand an unusual result or to see whether the same explanation fits another essay. Documents where the index target is absent remain eligible if the comparison target occurs.

Selection therefore considers discrepancies in both directions across the corpus, without requiring equal representation of the diagnostic groups. Group membership is retained when describing the selected cases.

This sample investigates how differences in segmentation, labeling, nuclearity, attachment, and relation-count denominators contribute to divergent target shares. Inspection assesses whether particular discrepancies reflect plausible alternative analyses, questionable assignments, or identifiable parser errors.

Together, the three samples support qualitative explanations of selected feature values and — to some extent — may _potentially_ shed some light on model differences. Their purposive selection limits conclusions about how frequently the identified mechanisms occur elsewhere in the corpus.

## Document-Level Qualitative Analysis

### Overall Assessment of the Paired Trees

For each selected essay, the exploration begins with the raw target count, the total number of relations and the target share for each variant. Then the passages that contributed those counts are inspected. Finally, the investigation returns to the essay-level figures to explain which decisions account for their similarity or difference.

It should be noted that counts and proportions provide complementary information. In a tree of fixed size, changing one label to the target raises the share by $1/T$, where $T$ is the total number of counted relations. For example, one assignment changes the proportion by 0.0625 in a tree containing 16 relations, compared with 0.01 in a tree containing 100 relations. Proportions from smaller trees are therefore more sensitive to individual labeling decisions (including the ones resulting from parser errors), which needs to be carefully taken into consideration.

### In-Depth Exploration of Target-Relation Nodes

The next step is in-depth qualitative exploration of every node labeled as the target relation.

The qualitative investigation is conducted by a single analyst. Cross-model node correspondence is established interpretively because differences in segmentation and hierarchical attachment frequently prevent exact alignment. The coding categories are used as heuristic tools for identifying sufficiently similar recurrent disagreement mechanisms rather than as a validated annotation scheme. _Assessments of parser plausibility should therefore be understood as potentially auditable interpretations by the analyst_. The qualitative analysis is intended to explain what generated selected quantitative patterns and to identify possible measurement artifacts.

To accomplish this analysis, “internal” comparative worksheets have been developed to be used with every document in the sample. In these coding sheets each target-relation-bearing node originating from the index parser is one row of the table. The columns of the table record the following information:

- the original passage from the essay (exact quotations are used here in the comparative worksheets, so any analytical decision can be revisited later);
- the label assigned by the index parser (the target relation);
- the (counterpart) label assigned by the comparison parser (if applicable);
- the “scope” of the node (`macro`, `intermediate` or `local`; see disambiguation below);
- the _tentative_ disagreement mechanism;
- the assessment of plausibility of the segmentation and the assignment of the relation label by the parser (in terms of a limited number of standardized coding labels);
- "free-form" assessment of the segmentation and of relation labeling by the analyst.

The “counterpart” node is identified by locating either or both of the same spans that make up the target-relation node in the comparison model output (tree). For a counterpart node to be considered even a partial counterpart at least one span must exist in the output of the comparison model. The decision on each node is made on a case-by-case basis, but basically there are three groups of cases:

- a full counterpart exists (when the same two spans make up a node in the comparison tree; this also covers the cases when nuclearity patterns are reversed);
- a partial counterpart exists (when only one of the spans of the index node is a span in a node in the comparison tree);
- no counterpart exists (when there are no corresponding spans in the comparison tree or when both spans do exist in the other tree but aren’t joined in one node).

In producing the free-form comment, the node being investigated in the output of the index and the comparison models is evaluated according to:

- compatibility with the respective inventory definitions of the relations for each of the models;
- overall segmentation coherence;
- semantic or pragmatic relationship between the spans;
- nuclearity;
- attachment scope;
- overt cues that may have resulted in (mis)labeling the relation as such;
- coherence within the surrounding tree.

These are interpretive judgments whose reasoning can be traced through the worksheet.

An example of the comparative coding worksheet:

| Node | Passage                                                                                                                                                                                                             | RRT analysis        | RRG counterpart          | Span scope   | Disagreement mechanism | Assessment (label) | Assessment (comment)                                                                             |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ------------------------ | ------------ | ---------------------- | ------------------ | ------------------------------------------------------------------------------------------------ |
| 1    | The exact quotation following this notation: `[the text of the left span]S --> [the text of the right span]N` (For example, an opening question and the answer developed across the essay)                          | `Solutionhood`      | `topic`, full            | macro        | ---                    | `AGREE`            | Same basic Q&A reading                                                                           |
| 2    | The exact quotation following this notation: `[the text of the left span]S --> [the text of the right span]N` (For example, a question followed by a more specific question offering alternatives)                  | `Solutionhood (SN)` | `elaboration (NS)`, full | local        | `ATT` + `CUE`          | `ALT`              | Both readings are possible. The second question develops the dilemma, which slightly favors RRG. |
| 3    | The exact quotation following this notation: `[the text of the left span]S --> [the text of the right span]N` (For example, a proposed problem–response link whose spans are divided differently in the other tree) | `Solutionhood`      | no counterpart           | intermediate | `NOMAP`                | `ALT`              | Plausible alternative analyses                                                                   |

_Table 4. Illustrative rows from a comparative coding worksheet._

The worksheet is organized around index-target nodes. Comparison-target nodes that do not have index-target counterparts are added as extra rows in the same table (e.g. there may be a `topic` relation in the comparison output that has no matching `Solutionhood` relation in the index tree; in such cases, the `topic` nodes will be covered as extra lines in the same table).

### Coding Categories Used

Two separate sets of coding categories are used respectively to indicate:

- **why** the parsers _may_ disagree;
- **how good (or “plausible”)** the competing analyses are.

One primary category is used to indicate the tentative mechanism of disagreement:

- `SEG` — segmentation difference (this indicates any differences in EDU boundaries, including “oversegmentation” or “undersegmentation”);
- `INV` — relation-inventory difference (this category is applied when there is a full counterpart in the comparison output but a different relation is assigned, which could be explained by a known difference in defining the relations in question in the inventories used by the parsers; `INV` is used for cases where a genuine difference in inventory organization helps explain the competing analyses);
- `ATT` — attachment or hierarchy difference (this category indicates differences in how spans are grouped or attached including differences in nuclearity patterns between the spans with the same boundaries in the index and the comparison trees);
- `CUE` — apparent sensitivity to a surface cue (`CUE` identifies an output pattern consistent with _potential_ sensitivity to an overt cue; it _does not claim to establish the model’s internal decision process_);
- `NOMAP` — no clean corresponding node can be established because the trees diverge too much (no single corresponding node could be identified in the other tree; the comment describes how that tree organizes the passage and what can still be judged about the index-model reading).

A secondary mechanism is also used when it is deemed necessary (e.g. a typical case would be `SEG + ATT`).

To assess the quality and plausibility of competing parser decisions the following categories are used:

- `AGREE` — same underlying interpretation despite different labels, which normally means:

    - the same underlying discourse configuration;
    - exact or sufficiently overlapping spans;
    - compatible relation function;
    - compatible nuclearity where nuclearity is interpretively relevant;

- `ALT` — plausible alternative analyses (a comment, however, can record a preference and explain it);
- `RRT?` — RRT assignment appears questionable;
- `RRG?` — RRG assignment appears questionable;
- `UNCLEAR` — evidence is insufficient to prefer either analysis.

Nuclearity is also recorded explicitly when:

- the parsers reverse the nucleus and satellite;
- nuclearity changes the interpretation or in some way leads to questioning the validity of this wider configuration of the node ([including its position in the overall hierarchy and vis-a-vis the so-called strong nuclearity](https://github.com/thenewvector/field-notes/blob/main/01-notes/2026-08-30-when-an-rst-relation-works-for-the-span-but-not-its-nucleus.md));
- the inventories define the relation partly through nuclearity.

“Scope” is assessed using the index model’s EDU segmentation. Root relations are classified as `macro`. Other nodes spanning 2–4 EDUs are classified as `local`. Among the _remaining nodes_, those covering at least 25% of the document (counted in terms of EDUs) are classified as `macro`, and those covering less than 25% (counted in EDUs) are classified as `intermediate`. The order above specifies how the current protocol treats a short span that also covers a quarter of a short essay. It should also be noted that these categories serve only as _descriptive shorthand_ for the exploration.

This is recorded because scale sometimes helps explain a parser difference, as it allows using this _shorthand_ to produce descriptions like this:

> RRT assigned several local `Solutionhood` relations between individual interrogative units, whereas RRG represented the same material through a smaller number of intermediate- or macro-level `topic` relations.

The public reports produced based on the internal comparative coding worksheets use document IDs, descriptions, counts, and _invented examples_ in case these are deemed necessary to illustrate a point.

### Worked Worksheet Example

The following _synthetic passage_ illustrates row 2 of Table 4.

> What am I supposed to do? Get rid of all my stuff or start acquiring even more stuff?

**RRT** links the two questions as `Solutionhood` (SN). The first raises a problem and the second supplies possible courses of action. **RRG** links the same two questions as `elaboration` (NS). The first is central and the second specifies the alternatives implicit in it. Both analyses have local scope and join exactly the same spans.

The assessment is `ALT`, leaning toward RRG. The second question develops the dilemma and leaves the choice open, which favors the elaboration reading. Its interrogative form makes `CUE` a tentative explanation for the RRT assignment, and the reversal of nuclearity is visible in the two trees. This passage contributes one `Solutionhood` assignment to the RRT count and zero `topic` assignments to the RRG count.

## Final Report for the Target Relation

The final report on the results of the analysis of a target relation is produced by consecutively summarizing the reports of each stage of the exploration. Based on the in-depth node-level exploration a short document-level report is produced to explain what qualitative pair-wise analysis of the two competing trees of the document revealed and what conclusions can be drawn from this comparison. Then a report is produced to summarize what has been discovered analyzing each sample (Sample A, Sample B, and Sample C if applicable). The findings reflected in these reports are finally used to produce a preliminary conclusion for this round of qualitative investigation (see e.g. the report on [`Solutionhood`](../reports/preliminary-report-solutionhood-topic-depr-rst.md)).

## Limitations

All the coding was performed by a single analyst and used purposively selected documents. Although the documents were selected in accordance with a rigorous procedure described above, this approach precludes any sweeping conclusion that the patterns witnessed in this qualitative exploration can be reported to be common in the whole corpus. Essays in which neither variant found the target relation were not inspected, so missed instances could go unnoticed.

Both parsers used are automatic and make mistakes, which was demonstrated during the qualitative inquiry. The trees were not corrected by hand. Where a comment prefers one reading, that is the analyst’s judgment, not a corrected annotation.

The coding categories have not been validated as an annotation scheme. No second analyst coded the same nodes, so there is no measure of agreement.

The RRT and RRG label inventories match only approximately, because they come from corpora annotated under different guidelines (for more details see [Chistova (2024)](https://aclanthology.org/2024.findings-acl.577/)).

The groups differ in more than their assumed mental condition and diagnosis. The group labeled as "depressed" is composed of patients who were 28 on average and came from a psychiatric hospital. The group labeled as "healthy" is comprised of individuals who were 23 on average and were university students ([Nikitina et al., 2025](https://doi.org/10.22363/2313-1683-2025-22-1-123-143), pp. 127, 131). The patients may have been coming out of an episode when they produced the essays: the authors of the original article exploring the essays raise this question but leave it open (p. 132).

The study compares the two groups as described above and as such it cannot be said to independently establish population-level differences or _causal effects_ of depression on discourse organization.

## Appendix

The blank worksheet below can be copied for a node that warrants a fuller account.

```text
**Node identifier**

**Passage**
> ...

**Index variant**
- Segmentation
- Relation
- Nuclearity
- Span scope (local, intermediate or macro)

**Comparison variant**
- Segmentation
- Relation
- Nuclearity
- Span scope (local, intermediate or macro)

**Assessment**
- Interpretation and grounds
- Possible disagreement mechanism
- Contribution to the document-level difference
```

_Template 1. Optional comparison worksheet._

[^1]: The description of the statistical analysis stage is being finalized and will be posted in the repository when it's ready. The code for this analysis is available in `notebooks/03_analyzing_stats.ipynb` and `src/analysis/statistics.py` of the current repository. 

[^2]: This is now in the works and will be posted in [reports](../reports) when it's ready.
