import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. Streamlit Page Configuration
# =========================================================

st.set_page_config(
    page_title="AI Soil Bioremediation System",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 AI-Assisted Soil Bioremediation Recommendation System")

st.write(
    """
    This system analyzes soil properties, identifies the main soil limitations,
    and recommends suitable beneficial bacteria using a scientific knowledge
    base combined with AI text similarity.
    """
)


# =========================================================
# 2. Load Bacterial Knowledge Base
# =========================================================

@st.cache_data
def load_knowledge_base():

    kb = pd.read_excel(
        "soil_bacteria_updated.xlsx",
        sheet_name="Bacteria_KB"
    )

    return kb


try:
    kb = load_knowledge_base()

except Exception as e:

    st.error(
        "Unable to load soil_bacteria_updated.xlsx. "
        "Make sure the file is in the same folder as the Streamlit application."
    )

    st.stop()


# =========================================================
# 3. Helper Functions
# =========================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def is_supported(value):

    """
    Determines whether a bacterial trait is supported by the
    supplied knowledge base.

    Values such as:
    Yes
    Supported
    High
    Moderate
    Low
    etc.
    """

    if pd.isna(value):
        return False

    value = normalize_text(value)

    unsupported = [
        "",
        "no",
        "not documented",
        "not documented in supplied text",
        "not primary",
        "none",
        "nan"
    ]

    if value in unsupported:
        return False

    return True


# =========================================================
# 4. Soil Salinity Classification
# =========================================================

def classify_salinity(ec):

    """
    EC is entered in dS/m.

    The thresholds should be adjusted later if the project
    adopts a specific published soil-classification standard.
    """

    if ec < 2:
        return "Low"

    elif ec < 4:
        return "Moderate"

    elif ec < 8:
        return "High"

    else:
        return "Very High"


# =========================================================
# 5. Soil Diagnosis
# =========================================================

def diagnose_soil(sample):

    problems = []

    # -------------------------
    # pH
    # -------------------------

    if sample["pH"] < 6.0:

        problems.append("Acidic pH")

    elif sample["pH"] > 7.8:

        problems.append("Alkaline pH")


    # -------------------------
    # EC / Salinity
    # -------------------------

    salinity_class = classify_salinity(sample["EC"])

    if salinity_class in ["High", "Very High"]:

        problems.append("High salinity")


    # -------------------------
    # Organic Matter
    # -------------------------

    if sample["Organic_Matter"] < 1.5:

        problems.append("Low organic matter")


    # -------------------------
    # Nitrogen
    # -------------------------

    if sample["N"] < 250:

        problems.append("Low N")


    # -------------------------
    # Phosphorus
    # -------------------------

    if sample["P"] < 10:

        problems.append("Low P")


    # -------------------------
    # Potassium
    # -------------------------

    if sample["K"] < 100:

        problems.append("Low K")


    # -------------------------
    # No major limitation
    # -------------------------

    if len(problems) == 0:

        problems.append("No major limitation")


    return problems, salinity_class


# =========================================================
# 6. Determine Required Bacterial Traits
# =========================================================

def required_traits(problems):

    traits = []

    if "Low N" in problems:

        traits.append("N_Fixation")


    if "Low P" in problems:

        traits.append("P_Solubilization")


    if "Low K" in problems:

        traits.append("K_Mobilization")


    if "High salinity" in problems:

        traits.append("Salt_Tolerance")


    if "Low organic matter" in problems:

        traits.append("OM_Decomposition")


    return traits


# =========================================================
# 7. Biological Compatibility Score
# =========================================================

def biological_score(row, problems, sample, salinity_class):

    score = 0
    reasons = []

    total_problems = 0
    covered_problems = 0

    # =====================================================
    # 1. Low Nitrogen
    # =====================================================

    if "Low N" in problems:

        total_problems += 1

        if is_supported(row.get("N_Fixation")):

            score += 4
            covered_problems += 1

            reasons.append(
                "supports biological nitrogen fixation"
            )

        else:

            reasons.append(
                "does not have documented nitrogen-fixation support"
            )


    # =====================================================
    # 2. Low Phosphorus
    # =====================================================

    if "Low P" in problems:

        total_problems += 1

        if is_supported(row.get("P_Solubilization")):

            score += 4
            covered_problems += 1

            reasons.append(
                "supports phosphate solubilization"
            )

        else:

            reasons.append(
                "does not have documented phosphate-solubilization support"
            )


    # =====================================================
    # 3. Low Potassium
    # =====================================================

    if "Low K" in problems:

        total_problems += 1

        if is_supported(row.get("K_Mobilization")):

            score += 4
            covered_problems += 1

            reasons.append(
                "supports potassium mobilization"
            )

        else:

            reasons.append(
                "does not have documented potassium-mobilization support"
            )


    # =====================================================
    # 4. High Salinity
    # =====================================================

    if "High salinity" in problems:

        total_problems += 1

        salt_tolerance = normalize_text(
            row.get("Salt_Tolerance")
        )

        if salinity_class == "Very High":

            if salt_tolerance in [
                "high",
                "very high",
                "high/supported",
                "supported"
            ]:

                score += 5
                covered_problems += 1

                reasons.append(
                    "has documented high salt-tolerance support"
                )

            elif salt_tolerance in [
                "moderate",
                "moderate/supported"
            ]:

                score += 2

                reasons.append(
                    "has moderate salt-tolerance support, which may be insufficient for very high salinity"
                )

            else:

                reasons.append(
                    "does not have documented salt-tolerance support"
                )

        else:

            if salt_tolerance in [
                "high",
                "very high",
                "high/supported",
                "supported"
            ]:

                score += 4
                covered_problems += 1

                reasons.append(
                    "has documented salt-tolerance support"
                )

            elif salt_tolerance in [
                "moderate",
                "moderate/supported"
            ]:

                score += 2

                reasons.append(
                    "has moderate salt-tolerance support"
                )

            else:

                reasons.append(
                    "does not have documented salt-tolerance support"
                )


    # =====================================================
    # 5. Low Organic Matter
    # =====================================================

    if "Low organic matter" in problems:

        total_problems += 1

        if is_supported(row.get("OM_Decomposition")):

            score += 3
            covered_problems += 1

            reasons.append(
                "has documented organic-matter related activity"
            )

        elif is_supported(row.get("PGPR")):

            score += 1

            reasons.append(
                "provides general plant-growth support"
            )

        else:

            reasons.append(
                "does not have documented organic-matter activity"
            )


    # =====================================================
    # 6. pH Compatibility
    # =====================================================

    pH_compatible = False

    try:

        pH_min = float(row["pH_min"])
        pH_max = float(row["pH_max"])

        if pH_min <= sample["pH"] <= pH_max:

            score += 2
            pH_compatible = True

            reasons.append(
                "soil pH is within the documented pH range"
            )

        else:

            score -= 2

            reasons.append(
                "soil pH is outside the documented pH range"
            )

    except:

        pass


    # =====================================================
    # 7. PGPR Support
    # =====================================================

    if is_supported(row.get("PGPR")):

        score += 1

        reasons.append(
            "has plant-growth-promoting activity"
        )


    # =====================================================
    # 8. Problem Coverage Bonus
    # =====================================================

    if total_problems > 0:

        coverage_ratio = (
            covered_problems / total_problems
        )

        # Additional bonus for covering multiple
        # detected soil problems.

        if coverage_ratio >= 0.75:

            score += 3

            reasons.append(
                f"covers {covered_problems} of {total_problems} detected soil problems"
            )

        elif coverage_ratio >= 0.50:

            score += 1.5

            reasons.append(
                f"covers {covered_problems} of {total_problems} detected soil problems"
            )

        else:

            reasons.append(
                f"covers only {covered_problems} of {total_problems} detected soil problems"
            )


    return score, covered_problems, reasons


    # =====================================================
    # Nitrogen
    # =====================================================

    if "Low N" in problems:

        if is_supported(row.get("N_Fixation")):

            score += 4

            matched_traits += 1

            reasons.append(
                "supports biological nitrogen fixation"
            )


    # =====================================================
    # Phosphorus
    # =====================================================

    if "Low P" in problems:

        if is_supported(row.get("P_Solubilization")):

            score += 4

            matched_traits += 1

            reasons.append(
                "supports phosphate solubilization"
            )


    # =====================================================
    # Potassium
    # =====================================================

    if "Low K" in problems:

        if is_supported(row.get("K_Mobilization")):

            score += 4

            matched_traits += 1

            reasons.append(
                "supports potassium mobilization"
            )


    # =====================================================
    # Organic Matter
    # =====================================================

    if "Low organic matter" in problems:

        if is_supported(row.get("OM_Decomposition")):

            score += 3

            matched_traits += 1

            reasons.append(
                "has documented organic-matter related activity"
            )

        elif is_supported(row.get("PGPR")):

            score += 1

            reasons.append(
                "provides general plant-growth support"
            )


    # =====================================================
    # Salinity
    # =====================================================

    if "High salinity" in problems:

        salt_tolerance = normalize_text(
            row.get("Salt_Tolerance")
        )

        if salt_tolerance in [
            "high",
            "very high",
            "high/supported",
            "supported"
        ]:

            score += 4

            matched_traits += 1

            reasons.append(
                "has documented salt-tolerance support"
            )

        elif salt_tolerance in [
            "moderate",
            "moderate/supported"
        ]:

            score += 2

            reasons.append(
                "has moderate salt-tolerance support"
            )


    # =====================================================
    # pH Compatibility
    # =====================================================

    try:

        pH_min = float(row["pH_min"])
        pH_max = float(row["pH_max"])

        if pH_min <= sample["pH"] <= pH_max:

            score += 2

            reasons.append(
                "soil pH is within the documented pH range"
            )

        else:

            score -= 2

            reasons.append(
                "soil pH is outside the documented pH range"
            )

    except:

        pass


    # =====================================================
    # PGPR Support
    # =====================================================

    if is_supported(row.get("PGPR")):

        score += 1

        reasons.append(
            "has plant-growth-promoting activity"
        )


    # =====================================================
    # Legume-specific consideration
    # =====================================================

    if "Low N" in problems:

        if normalize_text(
            row.get("Legume_Specific")
        ) in ["yes", "yes (legumes)", "supported"]:

            reasons.append(
                "particularly relevant when legumes are present"
            )


    return score, matched_traits, reasons


# =========================================================
# 8. AI Text Similarity
# =========================================================

def calculate_ai_similarity(kb, detected_problems):

    problem_text = " ".join(detected_problems)


    # Build AI profile if needed

    if "AI_Profile" not in kb.columns:

        kb["AI_Profile"] = ""


    kb["AI_Profile"] = kb["AI_Profile"].fillna("").astype(str)


    texts = (
        [problem_text]
        + kb["AI_Profile"].tolist()
    )


    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None
    )


    tfidf_matrix = vectorizer.fit_transform(texts)


    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    ).flatten()


    kb = kb.copy()

    kb["AI_Similarity"] = similarity_scores


    return kb


# =========================================================
# 9. Interface - Soil Sample
# =========================================================

st.header("🧪 Enter Soil Sample Data")


col1, col2 = st.columns(2)


with col1:

    sample_id = st.text_input(
        "Sample ID",
        value="S01"
    )


    pH = st.number_input(
        "pH",
        min_value=0.0,
        max_value=14.0,
        value=8.2,
        step=0.1
    )


    EC = st.number_input(
        "EC (dS/m)",
        min_value=0.0,
        value=5.0,
        step=0.1
    )


    OM = st.number_input(
        "Organic Matter (%)",
        min_value=0.0,
        value=1.0,
        step=0.1
    )


with col2:

    N = st.number_input(
        "Total Nitrogen (mg/kg)",
        min_value=0.0,
        value=200.0,
        step=1.0
    )


    P = st.number_input(
        "Available Phosphorus (mg/kg)",
        min_value=0.0,
        value=5.0,
        step=1.0
    )


    K = st.number_input(
        "Available Potassium (mg/kg)",
        min_value=0.0,
        value=100.0,
        step=1.0
    )


# =========================================================
# 10. Organic Carbon
# =========================================================

Carbon = OM / 1.724


st.info(
    f"Estimated Organic Carbon: {Carbon:.2f}%"
)


# =========================================================
# 11. Sample Dictionary
# =========================================================

sample = {

    "Sample_ID": sample_id,

    "pH": pH,

    "EC": EC,

    "Organic_Matter": OM,

    "Carbon": Carbon,

    "N": N,

    "P": P,

    "K": K
}


# =========================================================
# 12. Analyze Button
# =========================================================

if st.button(
    "🔬 Analyze Soil Sample",
    type="primary"
):


    # =====================================================
    # Soil Diagnosis
    # =====================================================

    detected_problems, salinity_class = diagnose_soil(
        sample
    )


    # =====================================================
    # Required Traits
    # =====================================================

    needed_traits = required_traits(
        detected_problems
    )


    # =====================================================
    # AI Similarity
    # =====================================================

    working_kb = calculate_ai_similarity(
        kb,
        detected_problems
    )


    # =====================================================
    # Bacteria Ranking
    # =====================================================

    results = []


    for _, row in working_kb.iterrows():

        biological_score_value, covered_problems, reasons = (
    biological_score(
        row,
        detected_problems,
        sample,
        salinity_class
    )
)


        # AI similarity is supporting evidence,
        # not the main decision factor.

        ai_score = row["AI_Similarity"] * 3


        final_score = (
            biological_score_value
            + ai_score
        )


        results.append({

            "Bacteria":
                row["Bacteria"],

            "Biological_Score":
                round(
                    biological_score_value,
                    2
                ),

            "AI_Similarity":
                round(
                    row["AI_Similarity"],
                    3
                ),

            "Final_Score":
                round(
                    final_score,
                    2
                ),

            "Main_Function":
                row.get(
                    "Main_Function",
                    ""
                ),

            "Primary_Problem":
                row.get(
                    "Primary_Problem",
                    ""
                ),

            "Covered_Problems":
                  covered_problems,

            "Reason":
                "; ".join(reasons)

        })


    result_df = pd.DataFrame(
        results
    )


    # =====================================================
    # Sort Results
    # =====================================================

    result_df = result_df.sort_values(
        "Final_Score",
        ascending=False
    ).reset_index(
        drop=True
    )


    # =====================================================
    # Display Diagnosis
    # =====================================================

    st.subheader(
        "🔎 Soil Diagnosis"
    )


    st.write(
        f"**Sample:** {sample_id}"
    )


    st.write(
        f"**Salinity Class:** {salinity_class}"
    )


    for problem in detected_problems:

        st.write(
            f"• {problem}"
        )


    # =====================================================
    # Required Biological Traits
    # =====================================================

    st.subheader(
        "🦠 Required Bacterial Traits"
    )


    if needed_traits:

        for trait in needed_traits:

            st.write(
                f"• {trait.replace('_', ' ')}"
            )

    else:

        st.write(
            "No specific bacterial treatment trait was triggered."
        )


    # =====================================================
    # Support Actions
    # =====================================================

    support_actions = []


    if "Low organic matter" in detected_problems:

        support_actions.append(
            "Consider improving soil organic matter through appropriate organic amendments."
        )


    if "High salinity" in detected_problems:

        support_actions.append(
            "Consider appropriate salinity-management practices such as drainage and irrigation management."
        )


    if "Alkaline pH" in detected_problems:

        support_actions.append(
            "Evaluate appropriate management practices for alkaline soil conditions."
        )


    if "Acidic pH" in detected_problems:

        support_actions.append(
            "Evaluate appropriate management practices for acidic soil conditions."
        )


    if support_actions:

        st.subheader(
            "🌱 General Support Actions"
        )


        for action in support_actions:

            st.write(
                f"• {action}"
            )


    # =====================================================
    # Bacteria Ranking
    # =====================================================

    st.subheader(
        "🧬 Recommended Bacteria Ranking"
    )


    display_columns = [

        "Bacteria",

        "Biological_Score",

        "AI_Similarity",

        "Final_Score",

        "Covered_Problems",

        "Main_Function",

        "Reason"

    ]


    st.dataframe(

        result_df[
            display_columns
        ],

        use_container_width=True,

        hide_index=True
    )


    # =====================================================
    # Top 3 Recommendations
    # =====================================================

    st.subheader(
        "🏆 Top Recommendations"
    )


    top_n = min(
        3,
        len(result_df)
    )


    for i in range(top_n):

        bacteria = result_df.iloc[i]

        st.markdown(
            f"""
            ### {i + 1}. {bacteria['Bacteria']}

            **Final Score:** {bacteria['Final_Score']}

            **Biological Score:** {bacteria['Biological_Score']}

            **AI Similarity:** {bacteria['AI_Similarity']}

            **Reason:** {bacteria['Reason']}
            """
        )


    # =====================================================
    # Best Recommendation
    # =====================================================

    best = result_df.iloc[0]


    st.success(
        f"Best recommended candidate: {best['Bacteria']}"
    )


    st.write(
        f"**Final Score:** {best['Final_Score']}"
    )


    st.write(
        f"**Reason:** {best['Reason']}"
    )


    # =====================================================
    # Scientific Disclaimer
    # =====================================================

    st.warning(
        """
        This system provides a knowledge-based AI recommendation.
        The recommendation should be experimentally validated before
        field application, and bacterial strains should be confirmed
        for identity, safety, and suitability for the target crop and soil.
        """
    )
