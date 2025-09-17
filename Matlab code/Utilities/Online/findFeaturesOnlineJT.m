function [ StructData, var ] = findFeaturesOnlineJT(Sensor, hardHist, StructData)

%
%
%
%
% ver 2.0 - altered for updated hardcoded thresholds. jan 2018
%


%% variables

%The features used. Change them below for something different and update here for title plotting.
labels = {'x GA', 'y', 'gyr y', 'log(TotAccelBA)'};% for Zirong`s data
% labels = {'z GA', 'x', 'gyr x', 'log(TotAccelBA)'}; % for Jonathan`s data
%% Quick code
    
     tic;
     StructData.func = {Sensor.xGA Sensor.ac(:,2) Sensor.y_gy log(Sensor.tABA)};   
%      StructData.func = {Sensor.zGA Sensor.ac(:,1) Sensor.x_gy log(Sensor.tABA)};% for Jonathan`s data
     StructData.logflag = [0 0 0 1];
     StructData.histCutOff.BB = {linspace(-1,0.8,100) linspace(-1,1,100) linspace(-20,20,100) linspace(-8,0.7,100)};
     for jj=1:length(hardHist);StructData.histCutOff.thresh{1,jj} = hardHist{jj};
    [ StructData ] = findHistogramCutOffsOnlineJT(StructData);
     end;
     var.labels = labels;toc
    
%      %     % define functions - from online code - checke to make sure it
%      is the same 
%     StructData.func{1,1} = data.accel.x_GA; % feature 1 - anterior-posterior X-axis from accelerometer % for Zirong`s data
% %     StructData.func{1,1} = data.accel.z_GA; % feature 1 - anterior-posterior % for Jonathan`s data
%     StructData.func{1,2} = data.accel.y; % feature 2 - dorsal-ventral y-axis from accelerometer
%     StructData.func{1,3} = data.gyro.y; % feature 3 - y axis from gyroscope 
% %     StructData.func{1,2} = data.accel.x; % feature 2 - dorsal-ventral y-axis from accelerometer % for Jonathan`s data
% %     StructData.func{1,3} = data.gyro.x; % feature 3 - y axis from gyroscope % for Jonathan`s data
%     StructData.func{1,4} = log(data.accel.totAccelBA); % feature 4 
%     StructData.logflag = [0 0 0 1]; % Flag for log feature

%%
    % define functions

%     StructData.func{1,1} = Sensor.zGA; % feature 1 - anterior-posterior
%     StructData.func{1,2} = Sensor.ac(:,1); % feature 2 - dorsal-ventral
%     StructData.func{1,3} = Sensor.x_gy; % feature 3  
%     StructData.func{1,4} = log(Sensor.tABA); % feature 4 
    
%     StructData.logflag = [0 0 0 1]; % Flag for log feature
    
    % define histogram limits
%     StructData.histCutOff.BB{1,1} = linspace(-1,0.8,100);% hist limits for feat1
%     StructData.histCutOff.BB{1,2} = linspace(-1,1,100);    % hist limits for feat2
%     StructData.histCutOff.BB{1,3} = linspace(-20,20,100);    % hist limits for feat3
%     StructData.histCutOff.BB{1,4} = linspace(-8,0.7,100);   % hist limits for feat4
%     
    
%     % define thresholds (hardcoded)
%   for jj=1:length(hardHist)
%                 
%               % Update with harcoded values
%                    StructData.histCutOff.thresh{1,jj} = hardHist{jj};
% 
%                 
%                 [ StructData ] = findHistogramCutOffsOnlineJT(StructData,3);
% %                 [AA,~] = hist(StructData.func{1,jj},StructData.histCutOff.BB{1,jj});
% %                 StructData.histCutOff.AA{1,jj} = AA;
% %                 StructData.histCutOff.threshNr{1,jj} = length(StructData.histCutOff.thresh{1,jj})-1;
%                 
%             
%     end
%     
% var.labels = labels;
%     
%end