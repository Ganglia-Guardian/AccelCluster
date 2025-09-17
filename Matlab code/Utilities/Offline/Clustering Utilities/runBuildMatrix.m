function [ newWin, distortion ] = runBuildMatrix(StructData, option, winVectors, unityBin)
%UNTITLED8 Summary of this function goes here
%   Detailed explanation goes here
%
%
%       Input Variables:
%       Option -> Type of matrix calculation
%                 1 - Using changepoints blocks provided in winVectors.
%                 2 - Using constant windows blocks
%
%       WinVectors -> Matrix with windows blocks if using changepoints(option
%                  1) obtained from findChangepoints function. In case of
%                  otion 2 the input is the value of the constant window in
%                  samples.
%
%       UnityBin -> bin size of unit size block within each changepopint block.
%                For the calculation of distortion within changepoint block.
%                Only used in option 1.
%
%
%
% (C) Vitor B. Paix?o, 2017
%     Champalimaud Research


if option == 1 %Changepoints
    
    if ~iscell(winVectors)
        error('WinVector must be a cell with all the changepoint block for option 1.')
    end

    windowSizeDistribution = cellfun('length',winVectors);
    tempThresh = StructData.histCutOff.thresh;
    logFlag = StructData.logflag;

    %% Building Matrix from changepoints
    unityWin = [];
    %unityBin = 100;

    resolution = unityBin;
    normFactor = sum(cell2mat(StructData.histCutOff.threshNr));
    distortion = zeros(size(winVectors,1),2);
    newWin = zeros(size(winVectors,1),normFactor);

    for kk = 1:size(winVectors,1)

        tmp = [];
        for i=1:size(tempThresh,2)
            if logFlag(1,i) %case log feature function

                tempHist = (histc((exp(StructData.func{1,i}(winVectors{kk,:})))',tempThresh{1,i}));

            else

                tempHist = (histc((StructData.func{1,i}(winVectors{kk,:}))',tempThresh{1,i}));

            end

            tempHist = tempHist(1,1:end-1) ./ windowSizeDistribution(kk,1);
            tmp = [tmp tempHist];
            tempHist = [];
        end
        newWin(kk,:) = tmp;



        % Distortion and nr of unity windows within each changepoint block
        W = unityBin;   
        unityIdx = winVectors{kk,:}(bsxfun(@plus, (1:W), 1+(0:(fix((length(winVectors{kk,:})-0)/(resolution))-1))'*(resolution))-1); %Windowing

        if size(unityIdx,1)>1

            tmp2 = [];
            for ii=1:size(tempThresh,2)
                if logFlag(1,i) %case log feature function

                    tempHist2 = (histc((exp(StructData.func{1,ii}(unityIdx)))',tempThresh{1,ii}))';

                else

                    tempHist2 = (histc((StructData.func{1,ii}(unityIdx))',tempThresh{1,ii}))';

                end

                tempHist2 = tempHist2(:,1:end-1) ./ unityBin;
                tmp2 = [tmp2 tempHist2];
                tempHist2 = [];
            end
            unityWin{1,kk} = tmp2;

            % calculate unity windows distances in relation to changepoint window
            dist2changpt = (normFactor - sum(bsxfun(@min, newWin(kk,:), unityWin{1,kk}),2)).^2;
            %updating values
            unityWin{1,kk}(:,end+1) = dist2changpt;
            distortion(kk,1) = sum(dist2changpt);
            distortion(kk,2) = size(dist2changpt,1);
        else
            unityWin{1,kk} = newWin(kk,:);
            unityWin{1,kk}(:,end+1) = 0;
            distortion(kk,1) = 0;
            distortion(kk,2) = 1;
        end

    end                                

elseif option == 2 %constant size bins

    if numel(winVectors)>1
        error('Window size must be a single element variable for constant size bins option')
    end
    
    slidePer = 0; % percentage of bin overlapping
    featureNR = length(StructData.histCutOff.BB);
    logFlag = StructData.logflag;
    
    % Windowing
    vectSignalLength = length(StructData.func{1,1});
    W = winVectors;
    slidePer = round(W*slidePer);   % percentage of sliding window in samples
    resolution = W - slidePer;
    idx = bsxfun(@plus, (1:W), 1+(0:(fix((vectSignalLength-slidePer)/(resolution))-1))'*(resolution))-1;
    
    % Buil matrix
    totalMatrix = [];
    for j=1:featureNR
        histMatrix = [];
        if ~logFlag(1,j) %case NOT log feature function
            
            tempFunc = StructData.func{1,j};
            histMatrix = histc((tempFunc(idx))', StructData.histCutOff.thresh{1,j});
        
        else % case of log function on feature variable
            
            tempFunc = StructData.func{1,j};
            histMatrix = histc((exp(tempFunc(idx)))', StructData.histCutOff.thresh{1,j});
            
        end
        
        totalMatrix = [totalMatrix histMatrix(1:end-1,:)' ./ W];
    end
    
    newWin = totalMatrix;
    distortion = idx;

    
end

end

