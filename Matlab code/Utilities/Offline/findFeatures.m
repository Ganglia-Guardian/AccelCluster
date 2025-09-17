function [ StructData, var ] = findFeatures(data, method, hardHist, preStruct)

% I am using this with Pipeline4ZirongJT.m
% ver 2.1 - altered for cum gyro. ago 2018
% ver 2.0 - altered for updated hardcoded thresholds. Jan 2018

if strcmp(method,'hardcoded') && nargin<3 % previously used hardcoded 082418 Zirong 
    error('Please input histogram Thresholds vector');
end

if nargin==4
    StructData = preStruct;
end

%% variables

%The features used. Change them below for something different and update here for title plotting.
labels = {'x GA', 'y', 'gyr y', 'log(TotAccelBA)'};% for Zirong`s data
% labels = {'z GA', 'x', 'gyr x', 'log(TotAccelBA)'}; % for Jonathan`s data
%% load pre processed files

    %load(filename, 'data','var');
    
%     % define functions
    StructData.func{1,1} = data.accel.x_GA; % feature 1 - anterior-posterior X-axis from accelerometer % for Zirong`s data
    StructData.func{1,2} = data.accel.y; % feature 2 - dorsal-ventral y-axis from accelerometer
    StructData.func{1,3} = data.gyro.y; % feature 3 - y axis from gyroscope 
    StructData.func{1,4} = log(data.accel.totAccelBA); % feature 4 
    StructData.logflag = [0 0 0 1]; % Flag for log feature
    
%     % define functions - from vitor new version 
%     StructData.func{1,1} = data.accel.x_GA;          % feature 1 - anterior-posterior
%     StructData.func{1,2} = data.accel.y;               % feature 2 - dorsal-ventral
%     StructData.func{1,3} = data.gyro.y;               % feature 3
% %     StructData.func{1,3} = get_gyro_cum(data.gyro.y);  % feature 3 - cumulative gyro
%     StructData.func{1,4} = log(data.accel.totAccelBA); % feature 4 - total body accel
%     StructData.logflag = [0 0 0 1];                    % Flag for log feature
    
%     % define histogram limits - try to adjust the limits but failed 
%     StructData.histCutOff.BB{1,1} = linspace(-1,0.8,100);% hist limits for feat1 0.3,1
%     StructData.histCutOff.BB{1,2} = linspace(-1.5,2,100);    % hist limits for feat2 -1.5,2,
% %     StructData.histCutOff.BB{1,3} = linspace(-20,20,100);    % hist limits for feat3 -4,1,
%     StructData.histCutOff.BB{1,3} = linspace(-2e4,2e4,100);% hist limits for feat3
%     StructData.histCutOff.BB{1,4} = linspace(-1,0.8,100);   % hist limits for feat4 -7,0.7
        
    %original version - previous used    - Zirong 08/23/20 
    % define histogram limits
    StructData.histCutOff.BB{1,1} = linspace(-1,0.8,100);% hist limits for feat1 0.3,1
    StructData.histCutOff.BB{1,2} = linspace(-1.5,2,100);    % hist limits for feat2 -1.5,2,
%   StructData.histCutOff.BB{1,3} = linspace(-20,20,100);    % - previous used
    StructData.histCutOff.BB{1,3} = linspace(-2e4,2e4,100);% hist limits for feat3
    StructData.histCutOff.BB{1,4} = linspace(-8,0.7,100);   % hist limits for feat4 -7,0.7
    
    % define thresholds
    switch(method)
        case 'threshold'
            % define Nr of thresholds
            StructData.histCutOff.threshNr{1,1} = 4; % previous values 4
            StructData.histCutOff.threshNr{1,2} = 3; % previous values 3
            StructData.histCutOff.threshNr{1,3} = 3; % previous values 3
            StructData.histCutOff.threshNr{1,4} = 2;
            
            [ StructData ] = findHistogramCutOffs(StructData, 1);
            
            
        case 'generic'
            
            [ StructData ] = findHistogramCutOffs(StructData, 2);
                       
            
        case 'hardcoded'
            for jj=1:length(hardHist)
                
                if isempty(hardHist{jj})
                    % If it's an empty threshold feature value and 
                    % In case the thresholds were not created yet. Create
                    % them empty. Otherwise do not update this feature
                    % threshold
                    if ~isfield(StructData.histCutOff,'thresh')
                        StructData.histCutOff.thresh{1,jj} = hardHist{jj};
                    end
                    
                else % If not empty, update with harcoded values
                    StructData.histCutOff.thresh{1,jj} = hardHist{jj};
                end
                
                [ StructData ] = findHistogramCutOffs(StructData,3);
%                 [AA,~] = hist(StructData.func{1,jj},StructData.histCutOff.BB{1,jj});
%                 StructData.histCutOff.AA{1,jj} = AA;
%                 StructData.histCutOff.threshNr{1,jj} = length(StructData.histCutOff.thresh{1,jj})-1;
                
            end
            
    end
    
var.labels = labels;
    
%end