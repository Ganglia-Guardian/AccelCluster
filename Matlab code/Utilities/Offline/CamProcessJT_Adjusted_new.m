function [importedcsv] = CamProcessJT_Adjusted_new(importedcsv, camlist)
    % Adjusts for large floating-point timestamps by scaling and converting to integers.

    for m = 1:length(camlist)
        
        camdata = importedcsv(camlist(1, m)).csv;
        timeStamps = camdata(:, 1);

        % Divide the original timestamp values by 1e9 to convert to seconds
        timeStamps = timeStamps / 1e9;

        % Ensure any NaN values in timeStamps are set to zero
        timeStamps(isnan(timeStamps)) = 0;
        timestampDecoded = timeStamps;
        % % Extract first cycle (first 7 bits)
        % cycle1 = bitshift(timeStamps, -25);
        % % Extract second cycle (next 13 bits)
        % cycle2 = bitand(bitshift(timeStamps, -12), 8191) / 8000;
        % 
        % % Decode timestamp by adding cycles and adjusting for overflow
        % timestampDecoded = double(cycle1) + cycle2;  % Cast cycle1 to double
        % overflows = [0; diff(timestampDecoded) < 0];
        % timestampDecoded = timestampDecoded + (cumsum(overflows) * 128);

        % Offset such that the first time is zero
        timestampDecoded = timestampDecoded - min(timestampDecoded);
        importedcsv(camlist(1, m)).decodedcamtime = timestampDecoded;
    end
end
