from sklearn.cluster import AffinityPropagation
import numpy as np
import pandas as pd
from typing import Dict

def getLabelsWithTimes(model: AffinityPropagation, digitizedPartitions: list[tuple[float, float, Dict[str, np.ndarray]]]) -> pd.DataFrame: 
    labels = model.labels_
    labelsWithTimes = pd.DataFrame({
        "startTime": [x[0] for x in digitizedPartitions], 
        "endTime": [x[1] for x in digitizedPartitions], 
        "clusterLabel": labels
    })
    return labelsWithTimes

