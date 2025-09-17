function idx_ts_combined = prepareIdxTs(idx_ts, na_timestamps, windowSize)

    % Reduce timestamps to one per window
    na_timestamps = na_timestamps(1:windowSize:end);

    % Create missing rows with NaN cluster
    na_clusters = NaN(size(na_timestamps));
    missing_rows = [na_timestamps(:), na_clusters(:)];

    % Combine and sort
    idx_ts_combined = [idx_ts; missing_rows];
    idx_ts_combined = sortrows(idx_ts_combined, 1);
end
