"""
visualizations.py
-----------------
EDA and analysis plots for the fraud detection project.
All saved to reports/figures/.
"""

import pandas as pd
import numpy as np
import logging, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

logger = logging.getLogger(__name__)
os.makedirs("reports/figures", exist_ok=True)


def plot_fraud_overview(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(15, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Class imbalance
    ax1 = fig.add_subplot(gs[0,0])
    counts = df["is_fraud"].value_counts().rename({0:"Legit",1:"Fraud"})
    bars = counts.plot(kind="bar", ax=ax1, color=["#22C55E","#EF4444"], edgecolor="white")
    ax1.set_title("Transaction Volume: Legit vs Fraud")
    ax1.tick_params(axis="x", rotation=0)
    for bar, val in zip(bars.patches, counts):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10, f"{val:,}", ha="center", fontsize=8)

    # 2. Fraud by hour
    ax2 = fig.add_subplot(gs[0,1])
    hourly_fraud = df.groupby("hour_of_day")["is_fraud"].mean()
    hourly_fraud.plot(ax=ax2, color="#EF4444", marker="o", markersize=3)
    ax2.set_title("Fraud Rate by Hour of Day")
    ax2.set_xlabel("Hour"); ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_:f"{y:.2%}"))
    ax2.axvspan(0, 5.5, alpha=0.1, color="red", label="Late night")
    ax2.legend(fontsize=8)

    # 3. Fraud by merchant category
    ax3 = fig.add_subplot(gs[0,2])
    cat_fraud = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=True)
    cat_fraud.plot(kind="barh", ax=ax3, color="#F97316")
    ax3.set_title("Fraud Rate by Merchant Category")
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f"{x:.2%}"))

    # 4. Amount distribution
    ax4 = fig.add_subplot(gs[1,0])
    for val, label, color in [(0,"Legit","#22C55E"),(1,"Fraud","#EF4444")]:
        df.loc[df["is_fraud"]==val,"amount"].clip(upper=50000).hist(
            bins=60, alpha=0.6, density=True, label=label, color=color, ax=ax4)
    ax4.set_title("Amount Distribution (clipped at 50K)")
    ax4.set_xlabel("Amount (₹)"); ax4.legend()

    # 5. Fraud by is_international
    ax5 = fig.add_subplot(gs[1,1])
    intl_fraud = df.groupby("is_international")["is_fraud"].mean().rename({0:"Domestic",1:"International"})
    intl_fraud.plot(kind="bar", ax=ax5, color=["#22C55E","#EF4444"], edgecolor="white")
    ax5.set_title("Fraud Rate: Domestic vs International")
    ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_:f"{y:.2%}"))
    ax5.tick_params(axis="x", rotation=0)

    # 6. New device flag
    ax6 = fig.add_subplot(gs[1,2])
    dev_fraud = df.groupby("is_new_device")["is_fraud"].mean().rename({0:"Known Device",1:"New Device"})
    dev_fraud.plot(kind="bar", ax=ax6, color=["#22C55E","#EF4444"], edgecolor="white")
    ax6.set_title("Fraud Rate: Known vs New Device")
    ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_:f"{y:.2%}"))
    ax6.tick_params(axis="x", rotation=0)

    fig.suptitle("Payment Fraud — EDA Overview", fontsize=15, y=1.01)
    plt.savefig("reports/figures/eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved eda_overview.png")


def plot_velocity_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for val, label, color in [(0,"Legit","#22C55E"),(1,"Fraud","#EF4444")]:
        df.loc[df["is_fraud"]==val,"transactions_last_1h"].clip(upper=10).hist(
            bins=15, alpha=0.6, density=True, label=label, color=color, ax=axes[0])
    axes[0].set_title("Txn Velocity (last 1h) by Fraud Status")
    axes[0].set_xlabel("Transactions in Last Hour"); axes[0].legend()

    burst_fraud = df.groupby((df["transactions_last_1h"]>=3).astype(int))["is_fraud"].mean()
    burst_fraud.index = ["Normal (<3 txns/hr)","Velocity Burst (>=3)"]
    burst_fraud.plot(kind="bar", ax=axes[1], color=["#22C55E","#EF4444"], edgecolor="white")
    axes[1].set_title("Fraud Rate: Normal vs Velocity Burst")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_:f"{y:.2%}"))
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig("reports/figures/velocity_analysis.png", dpi=150)
    plt.close()
    logger.info("Saved velocity_analysis.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = ["amount","hour_of_day","is_international","user_account_age_days",
            "transactions_last_1h","transactions_last_24h","is_new_device",
            "distance_from_home_km","is_fraud"]
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png", dpi=150)
    plt.close()
    logger.info("Saved correlation_heatmap.png")


def run_all_eda(df: pd.DataFrame) -> None:
    plot_fraud_overview(df)
    plot_velocity_analysis(df)
    plot_correlation_heatmap(df)
    logger.info("All EDA plots generated")
