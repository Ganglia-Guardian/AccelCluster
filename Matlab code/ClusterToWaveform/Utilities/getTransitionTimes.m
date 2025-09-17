function transition_times = getTransitionTimes(idx_ts_combined, n)
    transition_times = [];
    clusters = idx_ts_combined(:, 2);
    times = idx_ts_combined(:, 1);

    for i = 1:(length(clusters) - n)
        if all(clusters(i:i+n-1) == 0) && (clusters(i+n) ~= 0 && ~isnan(clusters(i+n)))
            transition_times(end+1, 1:2) = [times(i+n), clusters(i+n)]; 
        end
    end
end
