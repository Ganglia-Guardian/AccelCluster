function [Library, Clusters, na_timestamps] = loadSessionData(filename)
    if exist(filename, 'file') ~= 2
        error('File "%s" not found.', filename);
    end

    data = load(filename, "Clusters", "Library", "na_timestamps");

    if ~isfield(data, 'Clusters')
        error('Variable "Clusters" not found in "%s".', filename);
    elseif ~isfield(data, 'Library')
        error('Variable "Library" not found in "%s".', filename);
    end

    Clusters = data.Clusters;
    Library = data.Library;
    na_timestamps = data.na_timestamps;

    fprintf('Loaded Library, Clusters, and na_timestamps\n');
end
