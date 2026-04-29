# Cell 5: Composite Scoring System (v2 — Additive Model + Query Expansion)
# ============================================================================
# Requires: Cell 1 (dependencies), Cell 2 (environment), Cell 3 (retrieval),
#           Cell 4 (API keys + PoliticalScienceRetriever)
#
# v2 changes vs v1:
#   - LLM Query Expansion: Before scoring each country/dimension, asks the LLM
#     to generate country-specific local terms (armed groups, organizations,
#     local slang). These terms are injected into FAISS search queries to
#     improve retrieval of locally-relevant passages.
#   - Model selection moved here from Cell 4 (select_and_configure_model)
# ============================================================================

import dspy
import time

from typing import List, Dict, Optional, Tuple
import json
import re
from dataclasses import dataclass, asdict
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

# ============================================================================
# Select LLM model for scoring
# ============================================================================
print("📊 Composite Scoring System (v2 - Additive + Query Expansion)")
print("=" * 60)
select_and_configure_model()
print("=" * 60)

def truncate_passage(text: str, max_chars: int = 6000) -> str:
    """Truncate passage to max characters (~500 tokens), ending at sentence boundary if possible."""
    if len(text) <= max_chars:
        return text
    # Try to cut at sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars * 0.7:  # Only if we keep at least 70%
        return truncated[:last_period + 1]
    return truncated + "..."

print("📊 Composite Scoring System Initialized (v2 - Additive + Query Expansion)")

# ============================================================================
# SECTION 1: Define Indicator Configurations
# ============================================================================

# NEW SCORING METHODOLOGY (v7.9 - Additive Scoring):
# Both hard AND soft evidence are ALWAYS calculated and summed (0-2 scale).
#
# HARD EVIDENCE (5 indicators per dimension):
#   - Presence component: 0.1 per indicator present (max 0.5)
#   - Intensity component: Average intensity of present indicators × 0.5
#   - Sub-total: max 1.0
#
# SOFT EVIDENCE (5 sub-indicators per dimension):
#   - Presence component: 0.1 per sub-indicator present (max 0.5)
#   - Intensity component: avg intensity of present sub-indicators × 0.5
#   - Sub-total: max 1.0
#
# TOTAL = Hard(0-1) + Soft(0-1) = 0-2 scale
#
# Classification (4-tier): Low (<0.5), Limited (0.5-0.99), Medium (1.0-1.49), High (>=1.5)
#
# Presence override: If LLM says presence=NO but freq>0 or sev>0, override to YES.
#
# Example: Hard=0.65 (3 present, avg 0.7) + Soft=0.40 (2 present, avg 0.6) = 1.05 → Medium

# Hard evidence weights
HARD_PRESENCE_BUDGET = 0.5   # Max from hard presence component
HARD_INTENSITY_BUDGET = 0.5  # Max from hard intensity component
NUM_INDICATORS = 5  # 5 indicators per dimension
PRESENCE_WEIGHT_PER_INDICATOR = HARD_PRESENCE_BUDGET / NUM_INDICATORS  # 0.1 each

# Soft evidence weights (always calculated in additive model)
SOFT_PRESENCE_BUDGET = 0.5   # Max from soft presence component
SOFT_INTENSITY_BUDGET = 0.5  # Max from soft intensity component

# Collaboration indicators (all treated equally for presence)
COLLABORATION_INDICATORS = [
    'truces',
    'criminal_brokers',
    'criminal_repression',
    'criminal_surveillance',
    'illegal_economies'
]

# Confrontation indicators (all treated equally for presence)
CONFRONTATION_INDICATORS = [
    'extrajudicial_killings',
    'mass_imprisonment',
    'forced_displacement_criminals',
    'militarized_raids',
    'illicit_economy_control'
]

# Soft Collaboration Sub-Indicators (used when no hard evidence found)
SOFT_COLLABORATION_INDICATORS = [
    'criminal_violence_growth',
    'illegal_economy_expansion',
    'armed_group_proliferation',
    'selective_enforcement_gaps',
    'territorial_accommodation',
]

# Soft Confrontation Sub-Indicators (used when no hard evidence found)
SOFT_CONFRONTATION_INDICATORS = [
    'state_attributed_killings_rise',
    'mass_detention_patterns',
    'civilian_displacement_patterns',
    'security_emergency_declarations',
    'territorial_militarization',
]

print(f"✅ Collaboration indicators: {len(COLLABORATION_INDICATORS)}")
print(f"✅ Confrontation indicators: {len(CONFRONTATION_INDICATORS)}")
print(f"✅ Soft collaboration sub-indicators: {len(SOFT_COLLABORATION_INDICATORS)}")
print(f"✅ Soft confrontation sub-indicators: {len(SOFT_CONFRONTATION_INDICATORS)}")
print(f"✅ Hard evidence path: Presence({HARD_PRESENCE_BUDGET}) + Intensity({HARD_INTENSITY_BUDGET})")
print(f"   - Presence weight per indicator: {PRESENCE_WEIGHT_PER_INDICATOR:.3f}")
print(f"✅ Soft evidence (always calculated): 5 sub-indicators, Presence({SOFT_PRESENCE_BUDGET}) + Intensity({SOFT_INTENSITY_BUDGET})")
print(f"✅ Additive model: Total = Hard(0-1) + Soft(0-1) = 0-2 scale")

# ============================================================================
# SECTION 1.5: Configuration Parameters
# ============================================================================

# Multi-pass review parameter (for experimentation with smaller models)
# Set to 1 for single pass, 2-3 for multiple review rounds
N_REVIEW_PASSES = 1  # Default: single pass

print(f"✅ Review passes: {N_REVIEW_PASSES}")
print(f"✅ Query Expansion: ENABLED (per-country LLM term generation)")

# ============================================================================
# SECTION 2: Data Structures for Scores
# ============================================================================

@dataclass
class IndicatorScore:
    """Score for a single indicator"""
    indicator_name: str
    score: float  # 0-1 scale (intensity based on frequency + severity)
    presence: bool  # Was evidence found?
    frequency: int  # 0-4 scale (0=none, 1=rare, 2=occasional, 3=frequent, 4=very frequent)
    severity: int  # 0-4 scale (0=none, 1=minor, 2=moderate, 3=major, 4=extreme)
    evidence: List[str]  # List of relevant quotes/passages
    reasoning: str  # Explanation of the score
    sources: List[Dict]  # Source metadata (file, country, category)

@dataclass
class CompositeScore:
    """Composite score for collaboration or confrontation (Additive Model v7.9)"""
    score: float  # Final score (0-2) = hard_score + soft_score
    hard_score: float  # Hard path sub-total (0-1) = presence_score + intensity_score
    soft_score: float  # Soft path sub-total (0-1) = soft_presence_score + soft_intensity_score
    presence_score: float  # Hard presence component (0-0.5)
    intensity_score: float  # Hard intensity component (0-0.5)
    soft_presence_score: float  # Soft presence component (0-0.5)
    soft_intensity_score: float  # Soft intensity component (0-0.5)
    indicators_present: int  # Count of hard indicators with evidence
    soft_indicators_present: int  # Count of soft sub-indicators with evidence
    avg_intensity: float  # Average intensity of present hard indicators
    indicator_scores: Dict[str, IndicatorScore]  # Hard indicator scores
    soft_evidence: Dict[str, IndicatorScore]  # Soft sub-indicator scores (always populated)
    evidence_type: str  # Always "both" in v7.9
    justification: str  # Overall justification
    methodology: str  # How score was calculated
    expanded_terms: str  # Query expansion terms used for this dimension

@dataclass
class CaseScore:
    """Complete scoring for a case"""
    country: str
    time_period: str
    collaboration: CompositeScore
    confrontation: CompositeScore
    classification: str  # Which quadrant (High-High, High-Low, etc.)
    evidence_type: str  # Always "both" in additive model
    overall_summary: str

# ============================================================================
# SECTION 3: DSPy Signatures for Evidence Extraction
# ============================================================================

class ExpandLocalTerms(dspy.Signature):
    """Generate country-specific local terms to improve document retrieval.
    Use your knowledge of the country's political history to list names of
    specific actors, groups, events, and local terminology relevant to the dimension."""

    country = dspy.InputField(desc="Country being analyzed (may include time period in parentheses)")
    dimension = dspy.InputField(desc="Either 'collaboration' or 'confrontation' between state and non-state armed groups")
    time_period = dspy.InputField(desc="Time period of analysis (e.g. '2002-2010'), or 'unknown' if not specified")

    local_terms = dspy.OutputField(desc="Comma-separated list of 10-20 country-specific terms: names of armed groups, militias, criminal organizations, paramilitary forces, relevant leaders, specific operations, local terminology, and slang used in this country for these phenomena. Be specific to this country and time period.")

class ExtractEvidence(dspy.Signature):
    """Extract evidence for a specific indicator from passages"""

    indicator_name = dspy.InputField(desc="Name of the indicator to look for")
    indicator_definition = dspy.InputField(desc="Definition of what the indicator measures")
    context = dspy.InputField(desc="Retrieved passages from documents")
    country = dspy.InputField(desc="Country being analyzed")

    presence = dspy.OutputField(desc="YES if evidence found, NO if not found")
    evidence_quotes = dspy.OutputField(desc="List of 2-5 specific quotes showing evidence, or 'None found'")
    frequency_assessment = dspy.OutputField(desc="0-4 scale: how often this appears (0=never, 1=rare, 2=occasional, 3=frequent, 4=very frequent)")
    severity_assessment = dspy.OutputField(desc="0-4 scale: intensity/significance (0=none, 1=minor, 2=moderate, 3=major, 4=extreme)")
    reasoning = dspy.OutputField(desc="Brief explanation (2-3 sentences) of assessment")

class ScoreIndicator(dspy.Signature):
    """Convert evidence assessment to a 0-1 score"""

    indicator_name = dspy.InputField()
    presence = dspy.InputField(desc="Whether evidence was found")
    frequency = dspy.InputField(desc="Frequency score (0-4)")
    severity = dspy.InputField(desc="Severity score (0-4)")
    evidence = dspy.InputField(desc="Evidence quotes")

    score = dspy.OutputField(desc="Final score for this indicator on 0-1 scale, considering both frequency and severity")
    score_reasoning = dspy.OutputField(desc="Explanation of how frequency and severity were combined into final score")

class SynthesizeComposite(dspy.Signature):
    """Synthesize overall justification for composite score"""

    dimension = dspy.InputField(desc="Either 'collaboration' or 'confrontation'")
    indicator_scores = dspy.InputField(desc="JSON of all indicator scores")
    composite_score = dspy.InputField(desc="Final composite score (0-1)")
    presence_score = dspy.InputField(desc="Score from presence component (0-0.5)")
    intensity_score = dspy.InputField(desc="Score from intensity component (0-0.5)")
    soft_evidence_score = dspy.InputField(desc="0.0 if hard evidence path; captured in presence+intensity if soft path")
    indicators_present = dspy.InputField(desc="Number of indicators with evidence")
    country = dspy.InputField()

    justification = dspy.OutputField(desc="2-3 paragraph justification explaining the composite score, highlighting which indicators were present and their intensity levels (hard path), or explaining the structural patterns found as soft/indirect evidence (soft path)")

# ============================================================================
# SECTION 4: DSPy Modules for Indicator Scoring
# ============================================================================

class IndicatorExtractor(dspy.Module):
    """Extract and score a single indicator"""

    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractEvidence)
        self.score = dspy.ChainOfThought(ScoreIndicator)

    def forward(self, indicator_name: str, indicator_definition: str,
                context: str, country: str, sources: List[Dict]) -> IndicatorScore:
        """
        Extract evidence and calculate score for one indicator

        Args:
            indicator_name: Name of indicator (e.g., "peace_truces")
            indicator_definition: What this indicator measures
            context: Retrieved passages
            country: Country being analyzed
            sources: Metadata about source documents

        Returns:
            IndicatorScore object
        """

        # Extract evidence
        extraction = self.extract(
            indicator_name=indicator_name,
            indicator_definition=indicator_definition,
            context=context,
            country=country
        )

        # Parse presence
        presence = extraction.presence.upper().strip() == "YES"

        # Regex-based int extraction (robust to LLM formatting variations)
        def extract_int(text, default=0):
            match = re.search(r'\d+', str(text))
            if match:
                return int(match.group())
            return default

        # Parse frequency and severity
        frequency = extract_int(extraction.frequency_assessment, default=0 if not presence else 2)
        severity = extract_int(extraction.severity_assessment, default=0 if not presence else 2)

        # Presence override: if LLM said NO but gave non-zero freq/sev, override to YES
        if (frequency > 0 or severity > 0) and not presence:
            print(f"    ⚠️ Overriding Presence to TRUE (Severity={severity}, Freq={frequency})")
            presence = True

        # Get evidence quotes
        evidence_text = extraction.evidence_quotes
        if evidence_text.lower().strip() in ['none found', 'none', 'no evidence']:
            evidence = []
        else:
            # Split by newlines or numbered list
            evidence = [q.strip() for q in evidence_text.split('\n') if len(q.strip()) > 10]

        # Calculate score (intensity based on frequency + severity)
        scoring = self.score(
            indicator_name=indicator_name,
            presence="YES" if presence else "NO",
            frequency=str(frequency),
            severity=str(severity),
            evidence=evidence_text
        )

        # Parse score (0-1)
        try:
            final_score = float(scoring.score)
            # Ensure it's in 0-1 range
            final_score = max(0.0, min(1.0, final_score))
        except:
            # Fallback: combine frequency and severity
            # Formula: score = (frequency/4 * 0.5) + (severity/4 * 0.5)
            # This gives equal weight to how often it occurs and how severe it is
            final_score = (frequency / 4.0 * 0.5) + (severity / 4.0 * 0.5)

        return IndicatorScore(
            indicator_name=indicator_name,
            score=final_score,
            presence=presence,
            frequency=frequency,
            severity=severity,
            evidence=evidence,
            reasoning=extraction.reasoning,
            sources=sources
        )

# ============================================================================
# SECTION 5: Composite Scoring Module (v2 — Additive + Query Expansion)
# ============================================================================

# Global log of all expanded terms for researcher audit
query_expansion_log = {}

class CompositeScorer(dspy.Module):
    """Calculate composite collaboration or confrontation score using additive model (hard + soft, 0-2 scale)"""

    def __init__(self):
        super().__init__()
        self.indicator_extractor = IndicatorExtractor()
        self.retriever = PoliticalScienceRetriever(k=10)  # Retrieve more docs for scoring
        self.synthesize = dspy.ChainOfThought(SynthesizeComposite)
        self.expand_terms = dspy.ChainOfThought(ExpandLocalTerms)

    def _get_expanded_terms(self, country: str, dimension: str, time_period: Optional[str] = None) -> str:
        """
        Ask the LLM to generate country-specific local terms for better retrieval.
        One call per country/dimension, cached for reuse across indicators.
        """
        cache_key = f"{country}|{dimension}"

        # Check cache first
        if cache_key in query_expansion_log:
            print(f"  📝 Using cached expanded terms for {country}/{dimension}")
            return query_expansion_log[cache_key]

        print(f"\n🔍 QUERY EXPANSION: Generating local terms for {country} / {dimension}")

        # Extract time period from country name if present (e.g. "Colombia (2002–2010)")
        tp = time_period or "unknown"
        if "(" in country and ")" in country:
            tp = country.split("(")[1].rstrip(")")

        try:
            result = self.expand_terms(
                country=country,
                dimension=dimension,
                time_period=tp
            )
            terms = result.local_terms.strip()
        except Exception as e:
            print(f"  ⚠️ Query expansion failed: {e}")
            terms = ""

        # Cache and log
        query_expansion_log[cache_key] = terms

        if terms:
            print(f"  ✅ Expanded terms: {terms[:200]}{'...' if len(terms) > 200 else ''}")
        else:
            print(f"  ⚠️ No expanded terms generated")

        time.sleep(5)  # Rate limit after expansion call
        return terms

    def forward(self, country: str, dimension: str,
                indicators_list: List[str],
                time_period: Optional[str] = None,
                category_filter: Optional[str] = None,
                n_passes: int = 1) -> CompositeScore:
        """
        Calculate composite score for collaboration or confrontation

        METHODOLOGY (v2 - Additive Model + Query Expansion):
        - LLM generates country-specific terms ONCE per dimension
        - Terms are injected into all FAISS queries for that dimension
        - Always calculate BOTH hard and soft evidence
        - Hard: Presence(count×0.1) + Intensity(avg×0.5) = 0-1
        - Soft: Presence(count×0.1) + Intensity(avg×0.5) = 0-1
        - Total = Hard + Soft = 0-2 scale

        Args:
            country: Country to analyze
            dimension: "collaboration" or "confrontation"
            indicators_list: List of indicator names
            time_period: Optional time period filter
            category_filter: Optional category filter
            n_passes: Number of review passes (for experimentation)

        Returns:
            CompositeScore object
        """

        print(f"\n{'='*80}")
        print(f"Calculating {dimension.upper()} score for {country}")
        print(f"Methodology: Additive Scoring + Query Expansion (v2)")
        if time_period:
            print(f"Time period: {time_period}")
        if n_passes > 1:
            print(f"Review passes: {n_passes}")
        print(f"{'='*80}\n")

        # ====================================================================
        # QUERY EXPANSION: Get country-specific local terms (1 call per dimension)
        # ====================================================================
        expanded_terms = self._get_expanded_terms(country, dimension, time_period)

        # Define indicator definitions
        INDICATOR_DEFINITIONS = {
            # Collaboration
            'truces': 'Truces or ceasefire agreements (public or covert), and Negotiations or pacts that allow armed groups to retain territorial, coercive, or economic capacity in exchange for political or security benefits to the government. This does not include formal peace processes involving Disarmament, Demobilization, and Reintegration (DDR), where the objective is the dismantling of the armed group.',
            'criminal_brokers': 'Clientelistic arrangements occur when criminals, militias, or rebels act as local brokers for the incumbent government by distributing targeted material or protection-based benefits (e.g., food, money, security, or public jobs) to civilians in exchange for electoral support for the incumbent. These arrangements involve an implicit or explicit pact between government actors and armed groups. This does not include other types of brokers such as party activists, government officials, or civilian intermediaries without armed power',
            'criminal_repression': 'Repression of dissent refers to when criminal groups, rebels or militias carry out intentional and coordinated acts of violence or intimidation, on behalf of the central government, against identified political opponents, activists, journalists, or critics of the regime. This concept excludes repression carried out by formal state security institutions (e.g., police, military, intelligence services) or government censorship measures',
            'criminal_surveillance': 'Surveillance systems refer to coordinated arrangements in which criminals, militias, or rebel groups monitor, report on, and intimidate local residents on behalf of the government to discourage protest, collective action, or opposition organizing. These systems generally involve information gathering, presence-based intimidation, or neighborhood-level monitoring, rather than direct physical violence. This does not include surveillance carried out by formal state security institutions (e.g., police, military, intelligence services)',
            'illegal_economies': 'Involvement in illegal economies refers to coordinated participation of central government officials and non-state armed groups in criminal markets—such as drug trafficking, illegal mining, human trafficking, or arms smuggling—in which both parties benefit through shared profits, protection, or territorial control. This indicator applies when the collaboration is ongoing and organized, rather than isolated or individual corruption cases.',
            # Confrontation
            'extrajudicial_killings': 'Extrajudicial killings refer to the systematic use of lethal force by police, military, or intelligence units to kill members of non-state armed groups outside of judicial process, carried out under explicit or implicit authorization as part of a government-directed security strategy. This indicator does not include isolated or uncoordinated cases of police violence',
            'mass_imprisonment': ' Mass imprisonment refers to the large-scale and systematic detention of members or suspected affiliates of non-state armed groups carried out by police, military, or security agencies under a government-directed security strategy aimed at weakening or dismantling those groups. This indicator involves the collective incarceration of individuals without individualized criminal investigation or due process. This does not include routine law enforcement efforts or general anti-crime policies aimed at reducing impunity',
            'forced_displacement_criminals': "Forced displacement refers to the coercive removal of residents from territories controlled or contested by non-state armed groups, carried out by police, military, or security forces under a government-directed security strategy aimed at weakening or dislodging the armed group's territorial presence. These operations typically involve threats, intimidation, or direct violence, and are conducted without voluntary consent or adequate relocation guarantees. This indicator does not include voluntary evacuations, humanitarian relocations, or development-related resettlement programs,",
            'militarized_raids': 'Militarized raids refer to large-scale, time-limited offensive operations in which the military, police, or special security units are deployed into territories controlled or contested by non-state armed groups with the objective of capturing, weakening, or expelling those groups. These operations involve exceptional troop deployments, heavy weaponry, checkpoints, house searches, or cordon-and-search tactics, and are carried out under central government authorization. This indicator does not include routine policing patrols, small-scale arrest operations, or standard law enforcement actions',

            'illicit_economy_control': 'Control over illicit economies refers to the violent displacement or dismantling of non-state armed groups from illegal markets (e.g., drug trafficking, illegal mining, human trafficking, arms smuggling) by police, military, or intelligence forces, followed by the direct control, taxation, or management of those markets by state security actors. The defining feature is that the state seeks to replace, rather than cooperate with, the armed group in the illicit economy. This indicator does not include cases where government officials or security forces collaborate with armed groups to share profits or co-manage illicit markets. Instead, it applies only when state forces forcibly take over and dominate those markets.',
            # Soft Collaboration Sub-Indicators (structural patterns suggesting tacit collaboration)
            'criminal_violence_growth': 'A sustained increase in criminal violence (homicides, extortion, kidnappings) during the government transition period that suggests the state is tolerating or accommodating armed group activity rather than confronting it. The pattern implies tacit permission or strategic neglect rather than state incapacity.',
            'illegal_economy_expansion': 'Observable expansion of illegal economic activities (drug trafficking routes, illegal mining operations, contraband markets) during the transition period, suggesting government tolerance or complicity. Growth in scale, geographic reach, or diversification of criminal markets that would be difficult without some degree of state accommodation.',
            'armed_group_proliferation': 'The emergence of new non-state armed groups (criminal organizations, militias, insurgent factions) or the territorial expansion of existing ones during the transition, suggesting the state is not actively preventing their growth. This pattern implies strategic tolerance rather than mere incapacity.',
            'selective_enforcement_gaps': 'Systematic patterns where law enforcement is vigorous in some areas or against some groups but conspicuously absent in territories controlled by specific armed groups, suggesting deliberate non-enforcement as part of an implicit accommodation arrangement.',
            'territorial_accommodation': 'Evidence that the government has effectively ceded control of specific territories to non-state armed groups, allowing them to govern, tax, or administer areas without meaningful state challenge. This includes informal boundaries, parallel governance structures, or de facto autonomy granted to armed groups.',
            # Soft Confrontation Sub-Indicators (structural patterns suggesting violent confrontation)
            'state_attributed_killings_rise': 'A sustained increase in killings attributed to state security forces during the transition period, suggesting an escalating confrontation strategy against non-state armed groups. This includes deaths during security operations, encounters, or raids that follow patterns consistent with systematic targeting rather than isolated incidents.',
            'mass_detention_patterns': 'Large-scale detention campaigns targeting suspected members or affiliates of non-state armed groups, characterized by sweeping arrests, prolonged pre-trial detention, or emergency detention powers. The pattern suggests a systematic state strategy of incapacitation rather than routine law enforcement.',
            'civilian_displacement_patterns': 'Significant population displacement from conflict zones or areas contested between state forces and non-state armed groups, where displacement results from or accompanies military/police operations. The pattern suggests state confrontation strategies that prioritize territorial control over civilian protection.',
            'security_emergency_declarations': 'Government declarations of states of emergency, exception, siege, or similar extraordinary security measures in response to non-state armed group activity. Includes deployment of military forces for internal security, suspension of civil liberties, or imposition of curfews in specific territories.',
            'territorial_militarization': 'Significant increase in military or paramilitary presence in territories controlled or contested by non-state armed groups, including establishment of military bases, checkpoints, or permanent security installations. The pattern suggests a strategy of forceful territorial recovery rather than negotiated solutions.',
        }

        indicator_scores = {}
        all_context_for_soft = []  # Collect context for soft evidence analysis

        for indicator_name in indicators_list:
            print(f"\n📍 Processing: {indicator_name}")

            # Create search query with expanded terms injected
            search_query = f"{country} {dimension} {indicator_name} non-state armed groups militias gangs"
            if expanded_terms:
                search_query += f" {expanded_terms}"
            if time_period:
                search_query += f" {time_period}"

            # Retrieve relevant passages
            # NOTE: Pass country as metadata filter to get chunks FROM that country's directory
            # This prevents getting chunks that merely mention the country in text
            retrieval = self.retriever.forward(
                search_query,
                country=country,  # Filter by country metadata field
                category=category_filter
            )

            # Get source metadata
            sources = self.retriever.last_results

            # Combine passages
            context = "\n\n---\n\n".join(retrieval.passages[:20])  # Top 20

            # Collect context for soft evidence analysis
            if context.strip():
                all_context_for_soft.append(context)

            if not context.strip():
                print(f"  ⚠️ No relevant passages found for {indicator_name}")
                # Create empty score
                indicator_scores[indicator_name] = IndicatorScore(
                    indicator_name=indicator_name,
                    score=0.0,
                    presence=False,
                    frequency=0,
                    severity=0,
                    evidence=[],
                    reasoning="No relevant evidence found in corpus",
                    sources=[]
                )
                continue

            # Extract and score indicator
            indicator_score = self.indicator_extractor(
                indicator_name=indicator_name,
                indicator_definition=INDICATOR_DEFINITIONS.get(indicator_name, ""),
                context=context,
                country=country,
                sources=sources
            )

            indicator_scores[indicator_name] = indicator_score

            print(f"  ✅ Present: {indicator_score.presence} | Intensity: {indicator_score.score:.3f}")
            print(f"     Freq: {indicator_score.frequency} | Sev: {indicator_score.severity}")
            time.sleep(5)  # Rate limit: wait between indicator calls

        # ====================================================================
        # SCORING CALCULATION (v7.9 - Additive Scoring)
        # ====================================================================

        # ====================================================================
        # HARD EVIDENCE SCORING (always calculated)
        # ====================================================================
        present_indicators = [s for s in indicator_scores.values() if s.presence]
        indicators_present_count = len(present_indicators)

        print(f"\n📍 HARD EVIDENCE: {indicators_present_count}/{len(indicators_list)} indicators found")

        # Presence: 0.1 per indicator present (max 0.5)
        hard_presence_score = indicators_present_count * PRESENCE_WEIGHT_PER_INDICATOR

        # Intensity: average intensity of present indicators × 0.5
        if indicators_present_count > 0:
            avg_intensity = sum(s.score for s in present_indicators) / len(present_indicators)
            hard_intensity_score = avg_intensity * HARD_INTENSITY_BUDGET
        else:
            avg_intensity = 0.0
            hard_intensity_score = 0.0

        hard_score = hard_presence_score + hard_intensity_score

        # ====================================================================
        # SOFT EVIDENCE SCORING (always calculated)
        # ====================================================================
        print(f"\n📍 SOFT EVIDENCE: Processing sub-indicators ({dimension})")

        soft_indicator_list = SOFT_COLLABORATION_INDICATORS if dimension == "collaboration" else SOFT_CONFRONTATION_INDICATORS

        soft_indicator_scores = {}

        for soft_name in soft_indicator_list:
            print(f"\n  📍 Soft sub-indicator: {soft_name}")

            # Soft queries also get expanded terms
            soft_search_query = f"{country} {dimension} {soft_name.replace('_', ' ')} non-state armed groups transitions"
            if expanded_terms:
                soft_search_query += f" {expanded_terms}"
            if time_period:
                soft_search_query += f" {time_period}"

            soft_retrieval = self.retriever.forward(
                soft_search_query,
                country=country,
                category=category_filter
            )
            soft_sources = self.retriever.last_results
            soft_context = "\n\n---\n\n".join(truncate_passage(p) for p in soft_retrieval.passages[:10])

            if not soft_context.strip():
                print(f"    ⚠️ No passages found for {soft_name}")
                soft_indicator_scores[soft_name] = IndicatorScore(
                    indicator_name=soft_name,
                    score=0.0,
                    presence=False,
                    frequency=0,
                    severity=0,
                    evidence=[],
                    reasoning="No relevant evidence found in corpus",
                    sources=[]
                )
                continue

            soft_score_result = self.indicator_extractor(
                indicator_name=soft_name,
                indicator_definition=INDICATOR_DEFINITIONS.get(soft_name, ""),
                context=soft_context,
                country=country,
                sources=soft_sources
            )

            soft_indicator_scores[soft_name] = soft_score_result
            print(f"    ✅ Present: {soft_score_result.presence} | Intensity: {soft_score_result.score:.3f}")
            print(f"       Freq: {soft_score_result.frequency} | Sev: {soft_score_result.severity}")
            time.sleep(5)  # Rate limit: wait between indicator calls

        # Calculate soft scores using same math as hard path
        soft_present = [s for s in soft_indicator_scores.values() if s.presence]
        soft_present_count = len(soft_present)

        soft_presence_score = soft_present_count * PRESENCE_WEIGHT_PER_INDICATOR

        if soft_present_count > 0:
            soft_avg_intensity = sum(s.score for s in soft_present) / len(soft_present)
            soft_intensity_score = soft_avg_intensity * SOFT_INTENSITY_BUDGET
        else:
            soft_avg_intensity = 0.0
            soft_intensity_score = 0.0

        soft_score = soft_presence_score + soft_intensity_score

        # ====================================================================
        # ADDITIVE TOTAL (0-2 range)
        # ====================================================================
        composite_score_value = hard_score + soft_score
        evidence_type = "both"

        methodology_desc = (
            f"Additive Model (v2 + Query Expansion): "
            f"Hard={hard_score:.3f} (Pres={indicators_present_count}×{PRESENCE_WEIGHT_PER_INDICATOR:.3f}={hard_presence_score:.3f}, "
            f"Int={avg_intensity:.3f}×{HARD_INTENSITY_BUDGET}={hard_intensity_score:.3f}) + "
            f"Soft={soft_score:.3f} (Pres={soft_present_count}×{PRESENCE_WEIGHT_PER_INDICATOR:.3f}={soft_presence_score:.3f}, "
            f"Int={soft_avg_intensity:.3f}×{SOFT_INTENSITY_BUDGET}={soft_intensity_score:.3f})"
        )

        print(f"\n📊 {dimension.upper()} SCORE BREAKDOWN [ADDITIVE MODEL + QUERY EXPANSION]:")
        print(f"   Hard score: {hard_score:.3f} (pres={hard_presence_score:.3f}, int={hard_intensity_score:.3f}, {indicators_present_count} indicators)")
        print(f"   Soft score: {soft_score:.3f} (pres={soft_presence_score:.3f}, int={soft_intensity_score:.3f}, {soft_present_count} sub-indicators)")
        print(f"   COMPOSITE SCORE: {composite_score_value:.3f} (0-2 scale)")
        if expanded_terms:
            print(f"   Expanded terms used: {expanded_terms[:100]}...")

        # Generate justification
        indicator_scores_json = json.dumps({
            name: {
                'score': score.score,
                'presence': score.presence,
                'frequency': score.frequency,
                'severity': score.severity,
                'evidence_count': len(score.evidence),
                'reasoning': score.reasoning
            }
            for name, score in indicator_scores.items()
        }, indent=2)

        justification_result = self.synthesize(
            dimension=dimension,
            indicator_scores=indicator_scores_json,
            composite_score=str(composite_score_value),
            presence_score=str(hard_presence_score),
            intensity_score=str(hard_intensity_score),
            soft_evidence_score=str(soft_score),
            indicators_present=str(indicators_present_count),
            country=country
        )

        return CompositeScore(
            score=composite_score_value,
            hard_score=hard_score,
            soft_score=soft_score,
            presence_score=hard_presence_score,
            intensity_score=hard_intensity_score,
            soft_presence_score=soft_presence_score,
            soft_intensity_score=soft_intensity_score,
            indicators_present=indicators_present_count,
            soft_indicators_present=soft_present_count,
            avg_intensity=avg_intensity,
            indicator_scores=indicator_scores,
            soft_evidence=soft_indicator_scores,
            evidence_type=evidence_type,
            justification=justification_result.justification,
            methodology=methodology_desc,
            expanded_terms=expanded_terms
        )

# ============================================================================
# SECTION 6: Full Case Scoring System
# ============================================================================

class CaseScorer(dspy.Module):
    """Score a complete case for both collaboration and confrontation"""

    def __init__(self):
        super().__init__()
        self.composite_scorer = CompositeScorer()

    def forward(self, country: str,
                time_period: Optional[str] = None,
                category_filter: Optional[str] = None,
                n_passes: int = 1) -> CaseScore:
        """
        Calculate complete scores for a country case

        Args:
            country: Country to analyze
            time_period: Optional time period
            category_filter: Optional category filter
            n_passes: Number of review passes (for experimentation)

        Returns:
            CaseScore with both collaboration and confrontation scores
        """

        print(f"\n{'#'*80}")
        print(f"# SCORING CASE: {country}")
        print(f"# METHODOLOGY: Additive Scoring + Query Expansion (v2)")
        if time_period:
            print(f"# TIME PERIOD: {time_period}")
        if n_passes > 1:
            print(f"# REVIEW PASSES: {n_passes}")
        print(f"{'#'*80}\n")

        # Calculate collaboration score
        collaboration = self.composite_scorer(
            country=country,
            dimension="collaboration",
            indicators_list=COLLABORATION_INDICATORS,
            time_period=time_period,
            category_filter=category_filter,
            n_passes=n_passes
        )

        # Calculate confrontation score
        confrontation = self.composite_scorer(
            country=country,
            dimension="confrontation",
            indicators_list=CONFRONTATION_INDICATORS,
            time_period=time_period,
            category_filter=category_filter,
            n_passes=n_passes
        )

        # Classify into quadrant (4-tier system on 0-2 scale)
        # Low: <0.5, Limited: 0.5-0.99, Medium: 1.0-1.49, High: >=1.5
        def get_tier(score):
            if score < 0.5:
                return "Low"
            elif score < 1.0:
                return "Limited"
            elif score < 1.5:
                return "Medium"
            else:
                return "High"

        collab_tier = get_tier(collaboration.score)
        confr_tier = get_tier(confrontation.score)
        classification = f"{collab_tier} Collaboration, {confr_tier} Confrontation"

        # Evidence type is always "both" in additive model
        case_evidence_type = "both"

        # Generate overall summary
        overall_summary = f"""
{country} demonstrates {classification.lower()}.
Scoring model: Additive + Query Expansion (v2)

COLLABORATION SCORE: {collaboration.score:.3f}
  - Hard: {collaboration.hard_score:.3f} (pres={collaboration.presence_score:.3f}, int={collaboration.intensity_score:.3f}, {collaboration.indicators_present} indicators)
  - Soft: {collaboration.soft_score:.3f} (pres={collaboration.soft_presence_score:.3f}, int={collaboration.soft_intensity_score:.3f}, {collaboration.soft_indicators_present} sub-indicators)
  - Expanded terms: {collaboration.expanded_terms[:100]}...
{collaboration.justification}

CONFRONTATION SCORE: {confrontation.score:.3f}
  - Hard: {confrontation.hard_score:.3f} (pres={confrontation.presence_score:.3f}, int={confrontation.intensity_score:.3f}, {confrontation.indicators_present} indicators)
  - Soft: {confrontation.soft_score:.3f} (pres={confrontation.soft_presence_score:.3f}, int={confrontation.soft_intensity_score:.3f}, {confrontation.soft_indicators_present} sub-indicators)
  - Expanded terms: {confrontation.expanded_terms[:100]}...
{confrontation.justification}
"""

        return CaseScore(
            country=country,
            time_period=time_period or "Full period in corpus",
            collaboration=collaboration,
            confrontation=confrontation,
            classification=classification,
            evidence_type=case_evidence_type,
            overall_summary=overall_summary
        )

# ============================================================================
# SECTION 7: Initialize System
# ============================================================================

print("✅ Initializing Composite Scoring System (v2)...")
case_scorer = CaseScorer()
print("✅ System ready!\n")

# ============================================================================
# SECTION 8: Helper Functions for Output
# ============================================================================

def print_case_results(case_score: CaseScore, detailed: bool = True):
    """Pretty print case scoring results"""

    print(f"\n{'='*80}")
    print(f"CASE SCORING RESULTS: {case_score.country}")
    print(f"Time Period: {case_score.time_period}")
    print(f"Methodology: Additive Scoring + Query Expansion (v2)")
    print(f"Evidence Type: {case_score.evidence_type}")
    print(f"{'='*80}\n")

    print(f"📊 COMPOSITE SCORES (Additive Model, 0-2 scale):")
    print(f"  Collaboration: {case_score.collaboration.score:.3f}")
    print(f"    - Hard: {case_score.collaboration.hard_score:.3f} (pres={case_score.collaboration.presence_score:.3f}, int={case_score.collaboration.intensity_score:.3f}, {case_score.collaboration.indicators_present} indicators)")
    print(f"    - Soft: {case_score.collaboration.soft_score:.3f} (pres={case_score.collaboration.soft_presence_score:.3f}, int={case_score.collaboration.soft_intensity_score:.3f}, {case_score.collaboration.soft_indicators_present} sub-indicators)")
    print(f"    - Expanded terms: {case_score.collaboration.expanded_terms[:100]}...")
    print(f"  Confrontation: {case_score.confrontation.score:.3f}")
    print(f"    - Hard: {case_score.confrontation.hard_score:.3f} (pres={case_score.confrontation.presence_score:.3f}, int={case_score.confrontation.intensity_score:.3f}, {case_score.confrontation.indicators_present} indicators)")
    print(f"    - Soft: {case_score.confrontation.soft_score:.3f} (pres={case_score.confrontation.soft_presence_score:.3f}, int={case_score.confrontation.soft_intensity_score:.3f}, {case_score.confrontation.soft_indicators_present} sub-indicators)")
    print(f"    - Expanded terms: {case_score.confrontation.expanded_terms[:100]}...")
    print(f"  Classification: {case_score.classification}\n")

    if detailed:
        print(f"\n{'─'*80}")
        print(f"COLLABORATION INDICATORS:")
        print(f"{'─'*80}")
        for name, score_obj in case_score.collaboration.indicator_scores.items():
            presence_marker = "✓" if score_obj.presence else "✗"
            print(f"\n{presence_marker} {name.replace('_', ' ').title()}:")
            print(f"  Present: {score_obj.presence} | Intensity: {score_obj.score:.3f}")
            print(f"  Frequency: {score_obj.frequency}/4 | Severity: {score_obj.severity}/4")
            print(f"  Evidence: {len(score_obj.evidence)} quotes found")
            print(f"  Reasoning: {score_obj.reasoning}")

            # Show source files
            if score_obj.sources:
                source_files = set(s.get('source_file', 'unknown') for s in score_obj.sources)
                print(f"  Sources ({len(source_files)} files):")
                for src in list(source_files)[:3]:  # Show first 3
                    print(f"    - {src}")
                if len(source_files) > 3:
                    print(f"    ... and {len(source_files)-3} more")

            if score_obj.evidence:
                print(f"  Sample evidence:")
                for i, ev in enumerate(score_obj.evidence[:2], 1):
                    print(f"    {i}. {ev[:150]}...")

        # Collaboration Soft Sub-Indicators (always populated in additive model)
        print(f"\n{'─'*40}")
        print(f"COLLABORATION SOFT SUB-INDICATORS:")
        print(f"{'─'*40}")
        for name, score_obj in case_score.collaboration.soft_evidence.items():
            presence_marker = "✓" if score_obj.presence else "✗"
            print(f"\n{presence_marker} {name.replace('_', ' ').title()} (soft):")
            print(f"  Present: {score_obj.presence} | Intensity: {score_obj.score:.3f}")
            print(f"  Frequency: {score_obj.frequency}/4 | Severity: {score_obj.severity}/4")
            print(f"  Evidence: {len(score_obj.evidence)} quotes found")
            print(f"  Reasoning: {score_obj.reasoning}")
            if score_obj.evidence:
                print(f"  Sample evidence:")
                for i, ev in enumerate(score_obj.evidence[:2], 1):
                    print(f"    {i}. {ev[:150]}...")

        print(f"\n{'─'*80}")
        print(f"CONFRONTATION INDICATORS:")
        print(f"{'─'*80}")
        for name, score_obj in case_score.confrontation.indicator_scores.items():
            presence_marker = "✓" if score_obj.presence else "✗"
            print(f"\n{presence_marker} {name.replace('_', ' ').title()}:")
            print(f"  Present: {score_obj.presence} | Intensity: {score_obj.score:.3f}")
            print(f"  Frequency: {score_obj.frequency}/4 | Severity: {score_obj.severity}/4")
            print(f"  Evidence: {len(score_obj.evidence)} quotes found")
            print(f"  Reasoning: {score_obj.reasoning}")

            # Show source files
            if score_obj.sources:
                source_files = set(s.get('source_file', 'unknown') for s in score_obj.sources)
                print(f"  Sources ({len(source_files)} files):")
                for src in list(source_files)[:3]:  # Show first 3
                    print(f"    - {src}")
                if len(source_files) > 3:
                    print(f"    ... and {len(source_files)-3} more")

            if score_obj.evidence:
                print(f"  Sample evidence:")
                for i, ev in enumerate(score_obj.evidence[:2], 1):
                    print(f"    {i}. {ev[:150]}...")

        # Confrontation Soft Sub-Indicators (always populated in additive model)
        print(f"\n{'─'*40}")
        print(f"CONFRONTATION SOFT SUB-INDICATORS:")
        print(f"{'─'*40}")
        for name, score_obj in case_score.confrontation.soft_evidence.items():
            presence_marker = "✓" if score_obj.presence else "✗"
            print(f"\n{presence_marker} {name.replace('_', ' ').title()} (soft):")
            print(f"  Present: {score_obj.presence} | Intensity: {score_obj.score:.3f}")
            print(f"  Frequency: {score_obj.frequency}/4 | Severity: {score_obj.severity}/4")
            print(f"  Evidence: {len(score_obj.evidence)} quotes found")
            print(f"  Reasoning: {score_obj.reasoning}")
            if score_obj.evidence:
                print(f"  Sample evidence:")
                for i, ev in enumerate(score_obj.evidence[:2], 1):
                    print(f"    {i}. {ev[:150]}...")

    print(f"\n{'='*80}")
    print(f"OVERALL SUMMARY:")
    print(f"{'='*80}")
    print(case_score.overall_summary)

def save_results_json(case_score: CaseScore, filename: str):
    """Save results to JSON file (includes all details including evidence quotes and expanded terms)"""

    def _indicator_dict(indicator_scores):
        """Helper to serialize indicator scores dict"""
        return {
            name: {
                'score': score.score,
                'presence': score.presence,
                'frequency': score.frequency,
                'severity': score.severity,
                'evidence': score.evidence,
                'reasoning': score.reasoning,
                'sources': [s.get('source_file', 'unknown') for s in score.sources]
            }
            for name, score in indicator_scores.items()
        }

    def _dimension_dict(dim_score):
        """Helper to serialize a CompositeScore dimension"""
        return {
            'composite_score': dim_score.score,
            'hard_score': dim_score.hard_score,
            'soft_score': dim_score.soft_score,
            'hard_presence_score': dim_score.presence_score,
            'hard_intensity_score': dim_score.intensity_score,
            'soft_presence_score': dim_score.soft_presence_score,
            'soft_intensity_score': dim_score.soft_intensity_score,
            'indicators_present': dim_score.indicators_present,
            'soft_indicators_present': dim_score.soft_indicators_present,
            'avg_intensity': dim_score.avg_intensity,
            'evidence_type': dim_score.evidence_type,
            'justification': dim_score.justification,
            'expanded_terms': dim_score.expanded_terms,
            'indicators': _indicator_dict(dim_score.indicator_scores),
            'soft_evidence': _indicator_dict(dim_score.soft_evidence),
        }

    # Convert to dict
    result_dict = {
        'country': case_score.country,
        'time_period': case_score.time_period,
        'classification': case_score.classification,
        'evidence_type': case_score.evidence_type,
        'methodology': 'Additive Model + Query Expansion (v2)',
        'collaboration': _dimension_dict(case_score.collaboration),
        'confrontation': _dimension_dict(case_score.confrontation),
    }

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Results saved to: {filename}")

# ============================================================================
# SECTION 9: Excel Output Function
# ============================================================================

def save_results_excel(results: List[CaseScore], filename: str):
    """
    Save scoring results to a consolidated Excel file.
    Only includes scores, not reasoning/evidence (those are in JSON files).
    """

    wb = Workbook()
    ws = wb.active
    ws.title = "Country Scores"

    # Define headers
    headers = [
        "Country",
        "Time Period",
        "Classification",
        # Collaboration scores
        "Collab Total",
        "Collab Hard",
        "Collab Soft",
        "Collab Hard Presence",
        "Collab Hard Intensity",
        "Collab Soft Presence",
        "Collab Soft Intensity",
        "Collab Hard Indicators",
        "Collab Soft Indicators",
        # Collaboration individual indicators
        "Collab: Truces",
        "Collab: Criminal Brokers",
        "Collab: Criminal Repression",
        "Collab: Criminal Surveillance",
        "Collab: Illegal Economies",
        # Soft Collaboration sub-indicators
        "Soft Collab: Criminal Violence Growth",
        "Soft Collab: Illegal Economy Expansion",
        "Soft Collab: Armed Group Proliferation",
        "Soft Collab: Selective Enforcement Gaps",
        "Soft Collab: Territorial Accommodation",
        # Confrontation scores
        "Confr Total",
        "Confr Hard",
        "Confr Soft",
        "Confr Hard Presence",
        "Confr Hard Intensity",
        "Confr Soft Presence",
        "Confr Soft Intensity",
        "Confr Hard Indicators",
        "Confr Soft Indicators",
        # Confrontation individual indicators
        "Confr: Extrajudicial Killings",
        "Confr: Mass Imprisonment",
        "Confr: Forced Displacement",
        "Confr: Militarized Raids",
        "Confr: Illicit Economy Control",
        # Soft Confrontation sub-indicators
        "Soft Confr: State Attributed Killings Rise",
        "Soft Confr: Mass Detention Patterns",
        "Soft Confr: Civilian Displacement Patterns",
        "Soft Confr: Security Emergency Declarations",
        "Soft Confr: Territorial Militarization",
    ]

    # Write headers
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")
        cell.alignment = Alignment(horizontal="center", wrap_text=True)

    # Write data rows
    for row_idx, result in enumerate(results, 2):
        col = 1

        # Basic info
        ws.cell(row=row_idx, column=col, value=result.country); col += 1
        ws.cell(row=row_idx, column=col, value=result.time_period); col += 1
        ws.cell(row=row_idx, column=col, value=result.classification); col += 1

        # Collaboration scores
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.hard_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.soft_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.presence_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.intensity_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.soft_presence_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.collaboration.soft_intensity_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=result.collaboration.indicators_present); col += 1
        ws.cell(row=row_idx, column=col, value=result.collaboration.soft_indicators_present); col += 1

        # Collaboration individual indicators
        for indicator in COLLABORATION_INDICATORS:
            score_obj = result.collaboration.indicator_scores.get(indicator)
            if score_obj:
                ws.cell(row=row_idx, column=col, value=round(score_obj.score, 3))
            else:
                ws.cell(row=row_idx, column=col, value=0.0)
            col += 1

        # Soft Collaboration sub-indicators (always populated)
        for indicator in SOFT_COLLABORATION_INDICATORS:
            score_obj = result.collaboration.soft_evidence.get(indicator)
            if score_obj:
                ws.cell(row=row_idx, column=col, value=round(score_obj.score, 3))
            else:
                ws.cell(row=row_idx, column=col, value=0.0)
            col += 1

        # Confrontation scores
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.hard_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.soft_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.presence_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.intensity_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.soft_presence_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=round(result.confrontation.soft_intensity_score, 3)); col += 1
        ws.cell(row=row_idx, column=col, value=result.confrontation.indicators_present); col += 1
        ws.cell(row=row_idx, column=col, value=result.confrontation.soft_indicators_present); col += 1

        # Confrontation individual indicators
        for indicator in CONFRONTATION_INDICATORS:
            score_obj = result.confrontation.indicator_scores.get(indicator)
            if score_obj:
                ws.cell(row=row_idx, column=col, value=round(score_obj.score, 3))
            else:
                ws.cell(row=row_idx, column=col, value=0.0)
            col += 1

        # Soft Confrontation sub-indicators (always populated)
        for indicator in SOFT_CONFRONTATION_INDICATORS:
            score_obj = result.confrontation.soft_evidence.get(indicator)
            if score_obj:
                ws.cell(row=row_idx, column=col, value=round(score_obj.score, 3))
            else:
                ws.cell(row=row_idx, column=col, value=0.0)
            col += 1

    # Adjust column widths
    for col in range(1, len(headers) + 1):
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = 18

    # Add borders
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    for row in ws.iter_rows(min_row=1, max_row=len(results) + 1, max_col=len(headers)):
        for cell in row:
            cell.border = thin_border

    # Save
    wb.save(filename)
    print(f"\n📊 Excel results saved to: {filename}")

# ============================================================================
# SECTION 10: Batch Scoring Multiple Countries
# ============================================================================

def score_multiple_countries(countries: List[str],
                            category_filter: Optional[str] = None,
                            save_results: bool = True,
                            save_excel: bool = True,
                            n_passes: int = 1):
    """Score multiple countries in batch"""

    results = []

    for country in countries:
        print(f"\n{'#'*80}")
        print(f"Processing {country}...")
        print(f"{'#'*80}\n")

        try:
            result = case_scorer(
                country=country,
                category_filter=category_filter,
                n_passes=n_passes
            )

            results.append(result)

            # Print summary
            print(f"\n✅ {country}:")
            print(f"   Collab={result.collaboration.score:.3f} (hard={result.collaboration.hard_score:.3f}, soft={result.collaboration.soft_score:.3f})")
            print(f"   Confr={result.confrontation.score:.3f} (hard={result.confrontation.hard_score:.3f}, soft={result.confrontation.soft_score:.3f})")

            if save_results:
                filename = f'{OUTPUTS_PATH}/score_{country.replace(" ", "_").replace("/", "-")}.json'
                save_results_json(result, filename)

        except Exception as e:
            print(f"❌ Error scoring {country}: {e}")

    # Save consolidated Excel file
    if save_excel and results:
        excel_filename = f'{OUTPUTS_PATH}/all_country_scores.xlsx'
        save_results_excel(results, excel_filename)

    # Print query expansion audit log
    if query_expansion_log:
        print(f"\n{'='*80}")
        print(f"📝 QUERY EXPANSION AUDIT LOG")
        print(f"{'='*80}")
        for key, terms in query_expansion_log.items():
            country, dimension = key.split("|")
            print(f"\n  {country} / {dimension}:")
            print(f"    {terms}")

    return results

# ============================================================================
# SECTION 11: Batch Countries Analysis
# ============================================================================

# Build country list from actual chunk metadata (avoids encoding mismatches)
_backsliding_countries = sorted(set(
    chunk.get('country', 'unknown')
    for chunk in chunks_data
    if chunk.get('category') == 'Cases Democratic Backsliding'
))
print(f"📊 Backsliding countries in corpus: {len(_backsliding_countries)}")
for _c in _backsliding_countries:
    print(f"   {_c}")

countries_to_score = _backsliding_countries

print("\n" + "="*80)
print("BATCH SCORING: Multiple Countries")
print("Methodology: Additive Scoring + Query Expansion (v2)")
print("="*80 + "\n")

batch_results = score_multiple_countries(
    countries=countries_to_score,
    category_filter="Cases Democratic Backsliding",
    save_results=True,
    save_excel=True,
    n_passes=N_REVIEW_PASSES
)

# Create comparison table
print("\n" + "="*130)
print("BATCH SCORING COMPARISON")
print("="*130 + "\n")

print(f"{'Country':<30} {'Collab':>7} {'(Hard':>6} {'Soft)':>6} {'Confr':>7} {'(Hard':>6} {'Soft)':>6} {'Classification':<40}")
print("-" * 130)
for result in batch_results:
    print(f"{result.country:<30} "
          f"{result.collaboration.score:>7.3f} "
          f"{result.collaboration.hard_score:>6.3f} "
          f"{result.collaboration.soft_score:>6.3f} "
          f"{result.confrontation.score:>7.3f} "
          f"{result.confrontation.hard_score:>6.3f} "
          f"{result.confrontation.soft_score:>6.3f} "
          f"{result.classification:<40}")

# ============================================================================
# YOUR SCORING TASKS:
# ============================================================================

# TODO: Replace with countries from your corpus
# TODO: After manual validation (see Creating_Gold_Standard_Examples_Guide.md),
#       compare automated scores with your human scores
# TODO: Experiment with n_passes=2 or n_passes=3 to test if multiple review
#       passes improve results with smaller models

print("\n✅ Composite Scoring System (v2) ready for use!")
print("📚 See Creating_Gold_Standard_Examples_Guide.md for validation workflow")
print("\nScoring Formula (v2 - Additive Model + Query Expansion):")
print(f"  QUERY EXPANSION (1 LLM call per country/dimension):")
print(f"  - Generates local terms (armed groups, organizations, slang)")
print(f"  - Terms injected into all FAISS queries for that dimension")
print(f"  HARD EVIDENCE (always calculated):")
print(f"  - Presence: {PRESENCE_WEIGHT_PER_INDICATOR:.3f} per indicator (max {HARD_PRESENCE_BUDGET})")
print(f"  - Intensity: avg intensity × {HARD_INTENSITY_BUDGET}")
print(f"  - Sub-total: max 1.00")
print(f"  SOFT EVIDENCE (always calculated) - 5 sub-indicators:")
print(f"  - Presence: {PRESENCE_WEIGHT_PER_INDICATOR:.3f} per sub-indicator (max {SOFT_PRESENCE_BUDGET})")
print(f"  - Intensity: avg sub-indicator intensity × {SOFT_INTENSITY_BUDGET}")
print(f"  - Sub-total: max 1.00")
print(f"  TOTAL = Hard + Soft (0-2 scale)")
print(f"  Classification: Low (<0.5), Limited (0.5-0.99), Medium (1.0-1.49), High (>=1.5)")
print(f"  Presence override: freq>0 or sev>0 → presence=TRUE")
