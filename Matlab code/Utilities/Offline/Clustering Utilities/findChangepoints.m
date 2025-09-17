function [ winChangePts, winVectors, minPeak, windowSizeDistribution,changePts ] = findChangepoints( binSize, StructData, StructHistData, option, cutOffPer, cutOff, graphPlot)
%RUN_CHANGEPOINTS Find changepoints based on sliding windows
% 
% Version 2.2 - Graph option added
% Version 2.1 - Updated to include the log feature component - dec 2017.
% Version 2.0 - Not using the squared matrix.
%
% INPUTS:
%        binSize        - window size for the changepoint calculation
%        StructData     - structure with variable values. ex: StructData.func1(y_GA),
%                         StructData.func2(z),StructData.func3(totBA).
%        StructHistData - structure similar to histCutOff (BB1,BB2,BB3,AA(with all the
%                         histograms) and func(with all thethresholds));
%        option         - 1 uses histogram segmentation thresholds, 2 uses
%                         a 10 bin histogram between the min and maximum of
%                         StructHistData.BB variables.
%        cutOffPer      - cutoff value in parts of maxium value
%                         (default is 10 correspondig to max/10)
%        
%        cutOff         - Specific value
%
%        graphPlot      - Plot Graph? (Default = 1)
%
%%-------------------------------------------------------------------------

if ~exist('cutOffPer','var') || isempty(cutOffPer)
  cutOffPer = 10; %1/10 of maximumm value
end

if ~exist('graphPlot','var') || isempty(graphPlot)
  graphPlot = 1; %Plot graphs
end

%% Variables
a = StructData.func{1,1};
logFlag = StructData.logflag;

% Use already calculated values
if isempty(StructHistData)
    StructHistData = StructData.histCutOff;
    option = 3;
end


%% windowing... needed for changepoints analysis
slidePer = 0.8; % percentage of bin overlapping
W = binSize;
slidePer = round(W*slidePer);   % percentage of sliding window in samples
resolution = W - slidePer;
idx = bsxfun(@plus, (1:W), 1+(0:(fix((length(a)-slidePer)/(resolution))-1))'*(resolution))-1;


%% Matrix & histograms
%---------------------------------------------------------------------

if option==1 || option==3 % Values from input Thresholds or from within data structure 
    totalMatrix = [];
    for j=1:size(StructData.func,2)
        
        Data.func{1,j} = StructData.func{1,j};
        HistData.hist{1,j} = StructHistData.thresh{1,j}(1,:);
        
        if logFlag(1,j) %case log feature function
            HistData.matrix{1,j} = (histc((exp(Data.func{1,j}(idx)))',HistData.hist{1,j}))';
        else
            HistData.matrix{1,j} = (histc((Data.func{1,j}(idx))',HistData.hist{1,j}))';
        end

        totalMatrix = [totalMatrix HistData.matrix{1,j}(:,1:end-1)./binSize];
    end
            
    
elseif option==2 %generic histogram
    totalMatrix = [];
    histLength = 10;
    for j=1:size(StructData.func,2)
        
        if logFlag(1,j) %case log feature function
            Data.func{1,j} = StructData.func{1,j};
            histCutOffTemp = StructHistData.BB{1,j}(1,:);
            histCutOffTemp = linspace(min(histCutOffTemp),max(histCutOffTemp),histLength);
            histCutOffTemp = [-inf exp(histCutOffTemp) inf];
            HistData.matrix{1,j} = (histc((exp(Data.func{1,j}(idx)))',histCutOffTemp))';
        
        else
            Data.func{1,j} = StructData.func{1,j};
            histCutOffTemp = StructHistData.BB{1,j}(1,:);
            histCutOffTemp = linspace(min(histCutOffTemp),max(histCutOffTemp),histLength);
            histCutOffTemp = [-inf histCutOffTemp inf];
            HistData.matrix{1,j} = (histc((Data.func{1,j}(idx))',histCutOffTemp))'; 
  
        end

        totalMatrix = [totalMatrix HistData.matrix{1,j}(:,1:end-1)./binSize];
    end
end


%% Distances between points... should be able to accept big matrices now
%---------------------------------------------------------------------
tic
normFactor = sum(totalMatrix(1,:));
levelChgPts = 7;
Dtotal = zeros(levelChgPts,size(totalMatrix,1));
for i = 1:size(totalMatrix,1)-levelChgPts
    Dtotal(:,i) = -(normFactor - sum(bsxfun(@min, totalMatrix(i,:), totalMatrix(i+1:i+1+levelChgPts-1,:)),2)).^2;
end
% Final ones...
for i = size(totalMatrix,1)-levelChgPts+1:size(totalMatrix,1)
    temp = -(normFactor - sum(bsxfun(@min, totalMatrix(i,:), totalMatrix(i+1:end,:)),2)).^2;
    Dtotal(1:size(totalMatrix,1)-i,i) = temp;
end
toc

%% Changepoints
%---------------------------------------------------------------------
% changePts = zeros(size(diag(Dtotal),1),7);
% for ii=1:size(changePts,2)
%     changePts(ii+1:end,ii) = -diag(Dtotal,-ii);
% end
changePts = mean(-Dtotal,1);
changePts(1,end-1) = max(changePts); %Enforce a changepoint in the last element.

if (exist('cutOff','var') && ~isempty(cutOff))
    minPeak = cutOff;
else
    minPeak = max(changePts)/cutOffPer;
end

[pks,locs] = findpeaks(changePts,'minpeakheight', minPeak);
changePtsPeaksStart = [1; idx(locs'+1,1)];
changePtsPeaksEnd = [idx(locs'+1,1)-1; changePtsPeaksStart(end,1)+binSize];
if changePtsPeaksEnd(end,1) > size(a,1)
    changePtsPeaksEnd(end,1) = size(a,1);
end

%% Rebuild windows
%---------------------------------------------------------------------
winVectors = cell(size(changePtsPeaksStart,1),1);
for k=1:size(changePtsPeaksStart,1)
    winVectors{k,1} = (changePtsPeaksStart(k,1):changePtsPeaksEnd(k,1));
end
windowSizeDistribution = cellfun('length',winVectors);


%% Plotting
if graphPlot==1
    hFigure = figure(900);
    set(hFigure, 'Position', [0,0, 850, 400])
    axisPlot = 1:size(a,1);
    startCHG = ones(1,size(changePtsPeaksStart,1));
    plot(axisPlot,a,'r'); hold on
    bar(axisPlot(changePtsPeaksStart),startCHG,'FaceColor','none','EdgeColor','k');
    xlim([0 length(axisPlot)])
    
    hFigure = figure(99);
    set(hFigure, 'Position', [0,0, 850, 400])
    plot(changePts,'k');
    line([0 length(changePts)],[minPeak minPeak],'LineStyle','-.','Color', 'r')
    annotation('textbox',[0.15  0.7 0.1 0.2],'string',{['Nr chgPts: ' num2str(length(startCHG))];['MinPeak: ' num2str(minPeak)]},'FontSize',10,'fitBoxToText','on');
    xlim([0 length(changePts)])
    box off;
end


%% Outputs
%---------------------------------------------------------------------
winChangePts = [changePtsPeaksStart changePtsPeaksEnd];



end

