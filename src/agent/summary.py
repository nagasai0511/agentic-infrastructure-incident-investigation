"""Generate bounded, cited summaries of completed investigations."""

from .analyst import BedrockAnalyst
from .bedrock import BedrockLLM, InvalidBedrockResponseError
from .prompts import INVESTIGATION_SUMMARY_PROMPT
from .state import Assessment, InvestigationResult, InvestigationSummary
from .tracing import operation_scope


class BedrockInvestigationSummarizer:
    def __init__(self, llm: BedrockLLM) -> None:
        self._llm = llm

    def __call__(self, result: InvestigationResult) -> InvestigationSummary:
        if not result.assessment.confirmed_facts and not result.knowledge_sources:
            return InvestigationSummary(evidence=[], knowledge=[])
        payload = {
            "confirmed_facts": result.assessment.confirmed_facts[:10],
            "knowledge_sources": [
                {"index": index, "title": item.title, "content": item.content[:800]}
                for index, item in enumerate(result.knowledge_sources[:10])
            ],
        }
        with operation_scope("investigation_summary"):
            summary = self._llm.invoke_json(
                system_prompt=INVESTIGATION_SUMMARY_PROMPT,
                payload=payload,
                output_model=InvestigationSummary,
            )
        if len(summary.evidence) > 3 or len(summary.knowledge) > 3:
            raise InvalidBedrockResponseError("Investigation summary exceeds the item limit.")
        if any(
            not finding.statement.strip() or len(finding.statement) > 500
            for finding in summary.evidence + summary.knowledge
        ):
            raise InvalidBedrockResponseError("Investigation summary has an invalid statement.")
        permitted_refs = {
            (ref.evidence_index, ref.json_pointer)
            for fact in result.assessment.confirmed_facts[:10]
            for ref in fact.evidence_refs
        }
        for finding in summary.evidence:
            if (
                not finding.evidence_refs
                or finding.knowledge_refs
                or any(
                    (ref.evidence_index, ref.json_pointer) not in permitted_refs
                    for ref in finding.evidence_refs
                )
            ):
                raise InvalidBedrockResponseError("Evidence summary contains unsupported references.")
        for finding in summary.knowledge:
            if (
                not finding.knowledge_refs
                or finding.evidence_refs
                or any(
                    index < 0 or index >= min(len(result.knowledge_sources), 10)
                    for index in finding.knowledge_refs
                )
            ):
                raise InvalidBedrockResponseError("Knowledge summary contains unsupported references.")
        assessment = Assessment(
            confirmed_facts=summary.evidence,
            probable_causes=[],
            assumptions=[],
            missing_information=[],
            contradictions=[],
            recommendations=[],
            confidence="insufficient",
        )
        BedrockAnalyst._validate_evidence_support(
            assessment, result.evidence, result.knowledge_sources
        )
        return summary
