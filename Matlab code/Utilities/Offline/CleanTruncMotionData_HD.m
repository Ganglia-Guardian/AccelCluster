function [cleanedData] = CleanTruncMotionData_HD(motionData, windowSize)

%% Find Loss Percentages
num_rows = size(motionData, 1);
num_groups = floor(num_rows / windowSize);

loss_percentages = zeros(num_groups, 1);  % Preallocate

for i = 1:num_groups
    start_idx = (i - 1) * windowSize + 1;
    end_idx = i * windowSize;

    group = motionData(start_idx:end_idx, :);

    % Check for NaNs in any column per row
    rows_with_nan = any(isnan(group), 2);  

    num_real = sum(~rows_with_nan);
    loss_pct = 100 * (1 - num_real / windowSize);
    loss_percentages(i) = loss_pct;
end
%% Add Windows That Don't Have Percentages Losses Greater than percentageCutOff % from Data
percentageCutOff = 40; % hardcoded

cleanedData = [];%zeros(size(loss_percentages,1)*windowSize, size(motionData,2)); %Preallocating
for i = 1:(size(loss_percentages,1)*windowSize)
    if loss_percentages(ceil(i / windowSize)) <= percentageCutOff
        %cleanedData(i,:) = motionData(i,:);
        cleanedData(end+1,:)= motionData(i,:);
    end
end

%% Use Interpolation to fill in nan's that still exist

cleanedData(:, 4:12) = fillmissing(cleanedData(:, 4:12), 'linear', 1);
cleanedData(:, 4:12) = round(cleanedData(:, 4:12));
end