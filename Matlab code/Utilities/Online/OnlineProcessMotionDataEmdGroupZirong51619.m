function [trigger, outHistset state]=OnlineProcessMotionDataEmdGroupZirong51619(motionData,ProcessInput, Library, targetcluster, outHistset,state,oHcount);
 
%% Preonline


% %% variables
%     pcstart=1;
%     pcend=9;

%   accRg = 4;
%     gyrRg = 1000;
%     
%     filter param already calculated
%     a = [1.000000000000000  -0.984414127416097];
%     b = [0.992207063708048  -0.992207063708048];
%     fs = 200;
    %f_cut = 0.5;
    % [b,a] = butter (1, f_cut/(fs/2), 'high'):
    
 
% %% -- labels = {'z GA', 'x', 'gyr x', 'log(TotAccelBA)'};
%     % Histogram cutoffs for the features
%     histCutOff.thresh =  {[-inf linspace(-1,1,10) inf],[-inf linspace(-1.5,1,10) inf],[-Inf,-100,-50,0,50,100,Inf],[-Inf,-3,Inf]};
%     
    %% Online part
  
    
    % ======= Process data here ======= 
    %need to filter data, generate z.GA, x.accel, x.Gyro, log(TotalBA)
    %neeed to generate histogram based on features
    %need to compare feature pattern to an exemplar
    %if match criteria, trigger laser
  

    %% --- Pre Process
    
    vectLength = size(motionData,1);
    Sensor.ac = motionData(:,1:3) .*(ProcessInput.accRg / 32768);
    Sensor.gy = motionData(:,4:6) .*(ProcessInput.gyrRg / 32768);
    Sensor.all = medfilt1(Sensor.ac,7);
    Sensor.y_gy = medfilt1(Sensor.gy(:,2),7); % UPDATE Zirong Y GYRO from X GYRO JT
    Sensor.allBA=filtfilt(ProcessInput.b, ProcessInput.a, Sensor.all);
    
    Sensor.xGA = Sensor.all(:,1) - Sensor.allBA(:,1); % UPDATE ZIRONG X GA from Z GA JT
    [Sensor.tABA,Sensor.tA]=BAJT(Sensor.allBA,Sensor.all);
    
    %% get histogram
    outHist = [(histcounts((Sensor.xGA)', ProcessInput.histCutOffthresh{1,1}))./vectLength ...
        (histcounts((Sensor.ac(:,2))', ProcessInput.histCutOffthresh{1,2})) ./ vectLength ...
        (histcounts((Sensor.y_gy)', ProcessInput.histCutOffthresh{1,3}))./vectLength ...
        (histcounts((log(Sensor.tABA))',ProcessInput.histCutOffthresh{1,4}))./vectLength ...
        state...
        0];% removed exp in sensor ABA UPDATED FOR ZIRONG xGA, y Acc, y Gyro

    %% Emd Rule for matching histogram
%temp 
% outHist=Library.exemplars(8,:);
%targetcluster=8;

    exemplarset=Library.exemplars;
    outcome=[];
    
        for i=1:length(Library.exemplars(:,1))
            outcome(i,1)=emd(outHist,exemplarset(i,:),[1 10;11 22;23 28;29 30]);
        end
        
        trigger=0;
        for n=1:length(targetcluster(1,:))
            if any(outcome(targetcluster(1,n),1)==min(outcome(:,1))) & unique(ProcessInput.thresh30bot(1,n) <= outHist(1,30)) & unique(ProcessInput.thresh30top(1,n) >= outHist(1,30)) %outHist(1,30)
                trigger=1;
                outHist(1,32)=1;
            elseif trigger == 1
                trigger=1;
            elseif trigger == 0
                trigger=0;
            end
        end
        outHistset(oHcount,:)=outHist;
