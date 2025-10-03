import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

def remap_index(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """
    Remap DataFrame index using a mapping dictionary.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        mapping (dict): Dictionary mapping old index values to new values
        
    Returns:
        pd.DataFrame: DataFrame with remapped index
    """
    # Create a copy to avoid modifying the original DataFrame
    df = df.copy()
    
    # Create a new index using the mapping
    new_index = df.index.map(lambda x: mapping.get(x, x))
    
    # Assign the new index
    df.index = new_index
    
    return df

def set_index_labels(df: pd.DataFrame, labels: list) -> pd.DataFrame:
    """
    Set DataFrame index using a list of labels.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        labels (list): List of labels to use as index
        
    Returns:
        pd.DataFrame: DataFrame with new index labels
    """
    # Create a copy to avoid modifying the original DataFrame
    df = df.copy()
    
    # Set the new index
    df.index = labels
    
    return df

def plot_f1_scores(df_summary):
    """
    Plot F1-scores for CCDC-DL, EFM-DL, and EFM-RF models.
    
    Args:
        df_summary (pd.DataFrame): DataFrame containing the F1-scores
    """
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 6))

    # Set width of bars
    barWidth = 0.25

    # Set positions of the bars on X axis
    r1 = np.arange(len(df_summary.index))
    r2 = [x + barWidth for x in r1]
    r3 = [x + barWidth for x in r2]

    # Create the bars
    ax.bar(r1, df_summary[('ccdc_dl', 'f1-score')], width=barWidth, label='CCDC-DL')
    ax.bar(r2, df_summary[('efm_dl', 'f1-score')], width=barWidth, label='EFM-DL')
    ax.bar(r3, df_summary[('efm_rf', 'f1-score')], width=barWidth, label='EFM-RF')

    # Add labels and title
    plt.xlabel('Classes')
    plt.ylabel('F1-Score')
    plt.title('F1-Score Comparison')
    plt.xticks([r + barWidth for r in range(len(r1))], df_summary.index, rotation=45, ha='right')
    plt.legend()

    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(cm, labels, method):
    """
    Plot confusion matrix with proper label matching.
    
    Args:
        cm (np.ndarray): Confusion matrix
        labels (list): List of class labels
        method (str): Method name for the plot title
    """
    # Ensure labels match the confusion matrix dimensions
    if len(labels) != cm.shape[0]:
        print(f"Warning: Number of labels ({len(labels)}) doesn't match confusion matrix dimensions ({cm.shape[0]}).")
        # Create generic labels if there's a mismatch
        labels = [f"Class {i}" for i in range(cm.shape[0])]
    
    # Convert labels to strings
    labels = [str(label) for label in labels]
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap='Blues', ax=ax)
    
    # Customize the plot
    plt.title(f'Confusion Matrix: {method}')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Example usage:
# df_summary = pd.concat(reports, axis=1, keys=['ccdc_dl', 'efm_dl', 'efm_rf'])
# mapping = {0: 'Class A', 1: 'Class B', ...}  # Your mapping dictionary
# df_summary = remap_index(df_summary, mapping)
# plot_f1_scores(df_summary)

# Example usage:
# df_summary = pd.concat(reports, axis=1, keys=['ccdc_dl', 'efm_dl', 'efm_rf'])
# labels = ['non-wetlands', 'sandy_shoreline', 'muddy_shoreline', 'rocky_shoreline', 
#           'salt_marsh', 'salt_pan', 'perm_marsh', 'seas_marsh', 
#           'forested_wetlands', 'rice', 'reservoirs', 'saline_lake', 'lakes',
#           'tidal_river', 'ocean', 'river', 'stream', 'unclassified_water', 
#           'lagoons', 'accuracy', 'macro avg', 'weighted avg']
# df_summary = set_index_labels(df_summary, labels)
# plot_f1_scores(df_summary) 