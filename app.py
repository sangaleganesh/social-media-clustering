import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples

import io, os, warnings
warnings.filterwarnings('ignore')

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Social Media User Clustering", page_icon="📊", layout="wide")

# ── Plot Theme (same as notebook) ────────────────────────────────────────────
PALETTE = ["#E63946", "#457B9D", "#2ECC71", "#F4A261",
           "#9B59B6", "#1ABC9C", "#E74C3C", "#3498DB"]
BG     = "#0D1117"
CARD   = "#161B22"
ACCENT = "#E63946"
TEXT   = "#F0F6FC"
GRID   = "#30363D"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "text.color": TEXT, "grid.color": GRID,
    "grid.alpha": 0.4, "axes.grid": True,
    "font.family": "DejaVu Sans", "font.size": 11,
    "savefig.dpi": 180, "savefig.bbox": "tight",
    "savefig.facecolor": BG,
})

OUT = "clustering_outputs"
os.makedirs(OUT, exist_ok=True)

# ── User Type Labels based on followers, likes, comments ─────────────────────
def assign_user_type(row, cluster_profiles):
    """
    Followers, likes, comments, engagement नुसार user type ठरवतो
    """
    followers      = row['followers']
    avg_likes      = row['avg_likes']
    avg_comments   = row['avg_comments']
    avg_engagement = row['avg_engagement']
    post_count     = row['post_count']

    # ── Activity-based checks (सर्वात आधी) ──────────────────────────
    if post_count <= 2 and avg_engagement < cluster_profiles['avg_engagement'].quantile(0.25):
        return "😴 Inactive User"

    if post_count >= cluster_profiles['post_count'].quantile(0.75):
        return "📅 Daily User"

    # ── Followers-based checks ────────────────────────────────────────
    if followers >= 15000:
        if avg_engagement >= cluster_profiles['avg_engagement'].median():
            return "🌟 Mega Influencer"
        else:
            return "📢 Celebrity / Brand"
    elif followers >= 8000:
        if avg_likes >= cluster_profiles['avg_likes'].median():
            return "🔥 Power User"
        else:
            return "📈 Growing Creator"
    elif followers >= 5000:
        if avg_comments >= cluster_profiles['avg_comments'].median():
            return "💬 Community Builder"
        else:
            return "⭐ Rising Star"
    else:
        if avg_likes >= cluster_profiles['avg_likes'].median():
            return "💡 Niche Creator"
        else:
            return "📱 Casual User"

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:30px 0 10px 0;'>
    <h1 style='color:#F0F6FC; font-size:2.4rem;'>📊 Social Media User Clustering</h1>
    <p style='color:#8B949E;'>Likes · Comments · Followers · Engagement नुसार User Types काढतो</p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── File Upload ───────────────────────────────────────────────────────────────
st.header("📁 Task 1 — Upload & Load Dataset")
uploaded = st.file_uploader("📂 Instagram Analytics CSV file upload करा", type=["csv"])

if uploaded is not None:
    filename = uploaded.name
    df = pd.read_csv(io.BytesIO(uploaded.read()))

    st.write(f"✅ Dataset loaded: **{filename}**")
    st.write(f"   Shape: `{df.shape[0]:,} rows × {df.shape[1]} columns`")
    st.write(f"   Columns: `{list(df.columns)}`")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("📊 Data Types & Missing Values:")
    summary = pd.DataFrame({
        'dtype'   : df.dtypes,
        'missing' : df.isnull().sum(),
        'missing%': (df.isnull().mean() * 100).round(2),
        'unique'  : df.nunique()
    })
    st.dataframe(summary)

    st.write("📈 Descriptive Statistics:")
    st.dataframe(df.describe().T.round(3))

    # ── Task 2 — Feature Engineering & Scaling ────────────────────────────────
    st.markdown("---")
    st.header("🧹 Task 2 — Data Cleaning, Feature Engineering & Scaling")

    st.write("📌 Step 2.1 — User-level aggregation (likes, comments, followers, engagement)")

    # Aggregate per user
    user_df = df.groupby('account_id').agg(
        followers        = ('follower_count',    'first'),
        avg_likes        = ('likes',             'mean'),
        avg_comments     = ('comments',          'mean'),
        avg_shares       = ('shares',            'mean'),
        avg_saves        = ('saves',             'mean'),
        post_count       = ('post_id',           'count'),
        avg_engagement   = ('engagement_rate',   'mean'),
        followers_gained = ('followers_gained',  'mean'),
        avg_reach        = ('reach',             'mean'),
        avg_impressions  = ('impressions',       'mean'),
        viral_rate       = ('performance_bucket_label', lambda x: (x == 'viral').mean()),
    ).reset_index()

    st.write(f"   ✅ User profiles तयार झाले: **{user_df.shape[0]} accounts**")
    st.write(f"   Features: `{list(user_df.columns[1:])}`")
    st.dataframe(user_df.round(2))

    # Scaling
    st.write("📌 Step 2.2 — Standard Scaling (zero mean, unit variance)")
    cluster_features = ['followers', 'avg_likes', 'avg_comments', 'avg_shares',
                        'avg_saves', 'post_count', 'avg_engagement', 'avg_reach', 'viral_rate']
    X        = user_df[cluster_features].values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    st.write(f"   Raw X shape    : `{X.shape}`")
    st.write(f"   Scaled X shape : `{X_scaled.shape}`")
    st.write(f"   Mean (≈ 0)     : `{X_scaled.mean():.6f}`")
    st.write(f"   Std  (≈ 1)     : `{X_scaled.std():.6f}`")

    # PCA
    st.write("📌 Step 2.3 — PCA decomposition")
    pca2     = PCA(n_components=2, random_state=42)
    X_pca2   = pca2.fit_transform(X_scaled)
    pca3     = PCA(n_components=3, random_state=42)
    X_pca3   = pca3.fit_transform(X_scaled)
    pca_full = PCA(random_state=42).fit(X_scaled)

    st.write(f"   PCA 2D variance : `{pca2.explained_variance_ratio_.sum():.2%}`")
    st.write(f"   PCA 3D variance : `{pca3.explained_variance_ratio_.sum():.2%}`")
    st.write("✅ Preprocessing complete")

    # ── Task 3 — K-Means Clustering ───────────────────────────────────────────
    st.markdown("---")
    st.header("🤖 Task 3 — K-Means Clustering")

    K_RANGE    = range(2, 11)
    inertias   = []
    sil_scores = []
    km_models  = {}

    st.write("K-MEANS GRID SEARCH  (k-means++, n_init=20, max_iter=500)")
    grid_rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=500, random_state=42)
        km.fit(X_scaled)
        sc = silhouette_score(X_scaled, km.labels_)
        inertias.append(km.inertia_)
        sil_scores.append(sc)
        km_models[k] = km
        grid_rows.append({"k": k, "Inertia": round(km.inertia_, 2), "Silhouette": round(sc, 4)})

    st.dataframe(pd.DataFrame(grid_rows))

    best_k  = list(K_RANGE)[np.argmax(sil_scores)]
    kmeans  = km_models[best_k]
    labels  = kmeans.labels_
    user_df["cluster"] = labels

    st.write(f"✅ Optimal k = **{best_k}**  (silhouette = `{max(sil_scores):.4f}`)")

    # ── USER TYPE ASSIGN ──────────────────────────────────────────────────────
    user_df['user_type'] = user_df.apply(
        lambda row: assign_user_type(row, user_df), axis=1
    )

    st.write("📊 CLUSTER SUMMARY (mean per cluster):")
    summary_cols = ['followers', 'avg_likes', 'avg_comments', 'avg_shares', 'avg_engagement', 'viral_rate']
    cluster_stats = user_df.groupby("cluster")[summary_cols].mean().round(2)
    st.dataframe(cluster_stats)

    st.write("📊 CLUSTER SIZE:")
    sizes = user_df["cluster"].value_counts().sort_index()
    for c, s in sizes.items():
        pct = s / len(user_df) * 100
        st.write(f"   Cluster {c} : {s:3d} accounts  ({pct:.1f}%)")

    # ── Task 4 — Evaluation ───────────────────────────────────────────────────
    st.markdown("---")
    st.header("📏 Task 4 — Evaluation: Elbow Method + Silhouette Analysis")

    overall_sil = silhouette_score(X_scaled, labels)
    sil_samples = silhouette_samples(X_scaled, labels)

    st.write(f"Overall silhouette score (k={best_k}) : `{overall_sil:.4f}`")
    sil_rows = []
    for c in range(best_k):
        vals = sil_samples[labels == c]
        sil_rows.append({"Cluster": c, "Size": len(vals),
                         "Sil Mean": round(vals.mean(), 4), "Sil Std": round(vals.std(), 4)})
    st.dataframe(pd.DataFrame(sil_rows))

    # ── Task 5 — Visualisations ───────────────────────────────────────────────
    st.markdown("---")
    st.header("📊 Task 5 — Research-Paper Visualisations")

    colors = [PALETTE[i % len(PALETTE)] for i in range(best_k)]

    # FIG 1 — Elbow + Silhouette
    st.subheader("Fig 1 — Elbow Method & Silhouette Score")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Fig 1 — Optimal Cluster Selection: Elbow Method & Silhouette Analysis",
                 fontsize=13, fontweight="bold", color=TEXT, y=1.02)
    ax = axes[0]
    ax.plot(list(K_RANGE), inertias, "o-", color=ACCENT, lw=2.5, ms=8,
            markerfacecolor="white", markeredgewidth=2, markeredgecolor=ACCENT)
    ax.axvline(best_k, color="#F4A261", lw=1.8, ls="--", label=f"Optimal k={best_k}")
    ax.fill_between(list(K_RANGE), inertias, alpha=0.08, color=ACCENT)
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Inertia (Within-cluster SSE)", fontsize=11)
    ax.set_title("(a) Elbow Method", fontsize=12, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.set_xticks(list(K_RANGE))
    ax = axes[1]
    ax.plot(list(K_RANGE), sil_scores, "s-", color="#2ECC71", lw=2.5, ms=8,
            markerfacecolor="white", markeredgewidth=2, markeredgecolor="#2ECC71")
    ax.axvline(best_k, color="#F4A261", lw=1.8, ls="--",
               label=f"Best k={best_k} ({max(sil_scores):.3f})")
    ax.fill_between(list(K_RANGE), sil_scores, alpha=0.08, color="#2ECC71")
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Silhouette Score", fontsize=11)
    ax.set_title("(b) Silhouette Score vs k", fontsize=12, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.set_xticks(list(K_RANGE))
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 2 — Per-sample Silhouette
    st.subheader("Fig 2 — Per-sample Silhouette Plot")
    fig, ax = plt.subplots(figsize=(10, 6))
    y_lower = 10
    for c in range(best_k):
        vals    = np.sort(sil_samples[labels == c])
        size    = vals.shape[0]
        y_upper = y_lower + size
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=colors[c], alpha=0.85, edgecolor="none")
        ax.text(-0.06, y_lower + size / 2, f"C{c}",
                color=colors[c], fontsize=10, va="center", fontweight="bold")
        y_lower = y_upper + 12
    ax.axvline(overall_sil, color="white", lw=2.0, ls="--",
               label=f"Avg silhouette = {overall_sil:.3f}")
    ax.set_xlabel("Silhouette Coefficient", fontsize=11)
    ax.set_ylabel("Cluster Samples", fontsize=11)
    ax.set_title(f"Fig 2 — Per-sample Silhouette Plot  (k={best_k})",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.set_yticks([])
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 3 — PCA Scatter with User Types
    st.subheader("Fig 3 — K-Means Clusters in PCA Space (2D Projection)")
    fig, ax = plt.subplots(figsize=(10, 7))
    for c in range(best_k):
        mask = labels == c
        ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                   c=colors[c], s=110, alpha=0.82, edgecolors="none",
                   label=f"Cluster {c}  (n={mask.sum()})")
    centroids_pca = pca2.transform(kmeans.cluster_centers_)
    ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
               c="white", s=300, marker="*", zorder=5,
               label="Centroids", edgecolors=ACCENT, linewidths=1.5)
    for i, acc_id in enumerate(user_df['account_id']):
        ax.annotate(f"#{acc_id}", (X_pca2[i, 0], X_pca2[i, 1]),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color="#AAAAAA", alpha=0.7)
    ax.set_xlabel(f"PC1  ({pca2.explained_variance_ratio_[0]:.1%} variance)", fontsize=11)
    ax.set_ylabel(f"PC2  ({pca2.explained_variance_ratio_[1]:.1%} variance)", fontsize=11)
    ax.set_title("Fig 3 — K-Means Clusters in PCA Space (2D Projection)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, markerscale=1.2)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 4 — Followers vs Likes (User Type colored)
    st.subheader("Fig 4 — Followers vs Avg Likes (User Types)")
    fig, ax = plt.subplots(figsize=(11, 7))
    type_colors = {}
    unique_types = user_df['user_type'].unique()
    for i, ut in enumerate(unique_types):
        type_colors[ut] = PALETTE[i % len(PALETTE)]

    for ut in unique_types:
        mask = user_df['user_type'] == ut
        subset = user_df[mask]
        ax.scatter(subset['followers'], subset['avg_likes'],
                   c=type_colors[ut], s=200, alpha=0.9,
                   edgecolors='white', linewidths=0.8, label=ut, zorder=3)
        for _, row in subset.iterrows():
            ax.annotate(f"#{int(row['account_id'])}",
                        (row['followers'], row['avg_likes']),
                        textcoords="offset points", xytext=(7, 5),
                        fontsize=8, color="#AAAAAA", alpha=0.8)

    ax.axhline(user_df['avg_likes'].mean(), color='white', lw=1, ls='--', alpha=0.3, label="Global mean")
    ax.axvline(user_df['followers'].mean(), color='white', lw=1, ls='--', alpha=0.3)
    ax.set_xlabel("Followers Count", fontsize=12)
    ax.set_ylabel("Average Likes per Post", fontsize=12)
    ax.set_title("Fig 4 — Followers vs Avg Likes  (User Type Coloured)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 5 — Comments vs Engagement
    st.subheader("Fig 5 — Avg Comments vs Engagement Rate (User Types)")
    fig, ax = plt.subplots(figsize=(11, 7))
    for ut in unique_types:
        mask = user_df['user_type'] == ut
        subset = user_df[mask]
        ax.scatter(subset['avg_comments'], subset['avg_engagement'],
                   c=type_colors[ut], s=200, alpha=0.9,
                   edgecolors='white', linewidths=0.8, label=ut, zorder=3)
        for _, row in subset.iterrows():
            ax.annotate(f"#{int(row['account_id'])}",
                        (row['avg_comments'], row['avg_engagement']),
                        textcoords="offset points", xytext=(5, 4),
                        fontsize=8, color="#AAAAAA", alpha=0.8)
    ax.set_xlabel("Average Comments per Post", fontsize=12)
    ax.set_ylabel("Average Engagement Rate", fontsize=12)
    ax.set_title("Fig 5 — Comments vs Engagement Rate  (User Type Coloured)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 6 — User Type Bar Chart
    st.subheader("Fig 6 — User Type Distribution")
    fig, ax = plt.subplots(figsize=(10, 5))
    type_counts = user_df['user_type'].value_counts()
    bar_colors  = [type_colors.get(t, ACCENT) for t in type_counts.index]
    bars = ax.bar(type_counts.index, type_counts.values,
                  color=bar_colors, edgecolor=GRID, linewidth=0.8)
    for bar, val in zip(bars, type_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                str(val), ha='center', va='bottom', color=TEXT, fontsize=11, fontweight='bold')
    ax.set_xlabel("User Type", fontsize=11)
    ax.set_ylabel("Number of Users", fontsize=11)
    ax.set_title("Fig 6 — User Type Distribution",
                 fontsize=13, fontweight="bold", color=TEXT)
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 7 — Heatmap
    st.subheader("Fig 7 — Normalised Feature Heatmap per Cluster")
    heat_feats = ['followers', 'avg_likes', 'avg_comments', 'avg_shares', 'avg_engagement', 'viral_rate']
    hm   = user_df.groupby("cluster")[heat_feats].mean()
    hm_n = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(hm_n, ax=ax, cmap="RdYlGn", annot=True, fmt=".2f",
                linewidths=0.5, linecolor=BG,
                xticklabels=['Followers','Likes','Comments','Shares','Engagement','Viral%'],
                yticklabels=[f"Cluster {c}" for c in range(best_k)],
                cbar_kws={"shrink": 0.8})
    ax.set_title("Fig 7 — Normalised Feature Heatmap per Cluster",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=10)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # FIG 8 — PCA Scree
    st.subheader("Fig 8 — PCA Scree Plot")
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = len(pca_full.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(1, n_comp+1), pca_full.explained_variance_ratio_,
           color=ACCENT, alpha=0.75, label="Individual variance", zorder=2)
    ax.plot(range(1, n_comp+1), cumvar, "o--", color="#F4A261", lw=2, ms=5,
            label="Cumulative variance", zorder=3)
    ax.axhline(0.90, color="#2ECC71", lw=1.5, ls=":", label="90% threshold", zorder=1)
    n90 = np.argmax(cumvar >= 0.90) + 1
    ax.axvline(n90, color="#2ECC71", lw=1, ls="--", alpha=0.5)
    ax.text(n90 + 0.2, 0.5, f"{n90} PCs\n→ 90% var", color="#2ECC71", fontsize=9)
    ax.set_xlabel("Principal Component", fontsize=11)
    ax.set_ylabel("Explained Variance Ratio", fontsize=11)
    ax.set_title("Fig 8 — PCA Scree Plot (Feature Dimensionality Analysis)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.set_xlim(0.5, n_comp + 0.5)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # ── USER TYPE TABLE ───────────────────────────────────────────────────────
    st.markdown("---")
    st.header("👥 User Types — Followers · Likes · Comments नुसार")

    # Summary per user type
    type_summary = user_df.groupby('user_type').agg(
        Count        = ('account_id', 'count'),
        Avg_Followers = ('followers', 'mean'),
        Avg_Likes    = ('avg_likes', 'mean'),
        Avg_Comments = ('avg_comments', 'mean'),
        Avg_Shares   = ('avg_shares', 'mean'),
        Avg_Engagement = ('avg_engagement', 'mean'),
    ).round(1).sort_values('Avg_Followers', ascending=False)
    st.dataframe(type_summary, use_container_width=True)

    # Individual user table
    st.subheader("📋 प्रत्येक User चा Type")
    display_df = user_df[['account_id', 'user_type', 'cluster',
                           'followers', 'avg_likes', 'avg_comments',
                           'avg_shares', 'avg_engagement']].copy()
    display_df.columns = ['Account ID', 'User Type', 'Cluster',
                          'Followers', 'Avg Likes', 'Avg Comments',
                          'Avg Shares', 'Avg Engagement']
    display_df = display_df.sort_values('Followers', ascending=False).round(2)
    st.dataframe(display_df, use_container_width=True)

    # ── Final Summary ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.header("📋 Final Results Summary")
    st.write("=" * 65)
    st.write("     SOCIAL MEDIA USER CLUSTERING — FINAL RESULTS")
    st.write("=" * 65)
    st.write(f"  Dataset          : {len(df):,} posts  |  {user_df.shape[0]} unique accounts")
    st.write(f"  Features used    : followers, likes, comments, shares, engagement")
    st.write(f"  Algorithm        : K-Means++  (n_init=20, max_iter=500)")
    st.write(f"  Optimal k        : {best_k}")
    st.write(f"  Silhouette score : {overall_sil:.4f}  (overall)")
    st.write(f"  PCA 2D variance  : {pca2.explained_variance_ratio_.sum():.2%}")

    for ut, count in user_df['user_type'].value_counts().items():
        subset = user_df[user_df['user_type'] == ut]
        pct = count / len(user_df) * 100
        st.write(f"\n  {ut}")
        st.write(f"    Users      : {count} accounts ({pct:.1f}%)")
        st.write(f"    Followers  : {subset['followers'].mean():,.0f} avg")
        st.write(f"    Likes      : {subset['avg_likes'].mean():.1f} avg")
        st.write(f"    Comments   : {subset['avg_comments'].mean():.1f} avg")

    # ── Download ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💾 Results Download करा")
    csv = display_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ user_types.csv Download करा",
        data=csv,
        file_name="user_types.csv",
        mime="text/csv"
    )

else:
    st.info("👆 वरती CSV file upload करा — Instagram Analytics data")
    st.markdown("### ℹ️ हे App काय करते?")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🤖 K-Means Clustering**\n\nUsers ला activity नुसार groups मध्ये divide करते")
    with col2:
        st.markdown("**👥 User Types**\n\nFollowers · Likes · Comments नुसार categories देते")
    with col3:
        st.markdown("**📊 8 Graphs**\n\nElbow, Silhouette, PCA, Heatmap सगळं दाखवते")
