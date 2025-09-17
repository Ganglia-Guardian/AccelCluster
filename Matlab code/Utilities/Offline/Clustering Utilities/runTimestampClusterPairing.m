
% Maps motion data timestamps to the cluster idx
function [idxPairs] = runTimestampClusterPairing(windowSize, motion_ts,idx)

    % Extract one timestamp per window
    sampled_ts = motion_ts(1:windowSize:end);

    % Ensure same number of elements
    min_len = min(length(sampled_ts), length(idx));
    sampled_ts = sampled_ts(1:min_len);
    idx = idx(1:min_len);

    % Combine into pairs
    idxPairs = [sampled_ts(:), idx(:)];

    % Combine into table
    idxPairs = table(idx(:), sampled_ts(:), ...
                     'VariableNames', {'ClusterIdx','Timestamp'});
end