function [outHist] = processDataOnlineJT_vitor(motionData, ExemplarDB, exemplar)

%% One liner
time=[];
for i=1:10000
tic;accRg = 4;gyrRg = 1000;a = [1.000000000000000  -0.984414127416097];b = [0.992207063708048  -0.992207063708048];histCutOff.thresh =  {[-inf linspace(-1,1,10) inf],[-inf linspace(-1.5,1,10) inf],[-Inf,-100,-50,0,50,100,Inf],[-Inf,-3,Inf]};vectLength = size(motionData,1);Sensor.ac = motionData(:,1:3) .*(accRg / 32768);Sensor.gy = motionData(:,4:6) .*(gyrRg / 32768);Sensor.all = medfilt1(Sensor.ac,7);Sensor.x_gy = medfilt1(Sensor.gy(:,1),7);Sensor.allBA=filtfilt(b, a, Sensor.all);Sensor.zGA = Sensor.all(:,3) - Sensor.allBA(:,3);[Sensor.tABA,Sensor.tA]=BAJT(Sensor.allBA,Sensor.all);outHist = [(histcounts((Sensor.zGA)', histCutOff.thresh{1,1}))./vectLength, (histcounts((Sensor.ac(:,1))', histCutOff.thresh{1,2})) ./ vectLength, (histcounts((Sensor.x_gy)', histCutOff.thresh{1,3}))./vectLength, (histcounts((exp(Sensor.tABA))',histCutOff.thresh{1,4}))./vectLength];z(i)=toc;i=i+1;
time(i,1)=z;
end


%% Normal format
time2=[];
for i=1:10000
    tic
    %% variables & constants
    
    ExemplarDB = TestExemplar;
    exemplar = 1;
    
    accRg = 4;
    gyrRg = 1000;
    
    % filter param already calculated
    a = [1.000000000000000  -0.984414127416097];
    b = [0.992207063708048  -0.992207063708048];
    %fs = 200;
    %f_cut = 0.5;
    % [b,a] = butter (1, f_cut/(fs/2), 'high'):
    
    %% Motion Data
    
    
    %% -- labels = {'z GA', 'x', 'gyr x', 'log(TotAccelBA)'};
    % Histogram cutoffs for the features
    histCutOff.thresh =  {[-inf linspace(-1,1,10) inf],[-inf linspace(-1.5,1,10) inf],[-Inf,-100,-50,0,50,100,Inf],[-Inf,-3,Inf]};
    
    %% --- Pre Process
    
    vectLength = size(motionData,1);
    Sensor.ac = motionData(:,1:3) .*(accRg / 32768);
    Sensor.gy = motionData(:,4:6) .*(gyrRg / 32768);
    Sensor.all = medfilt1(Sensor.ac,7);
    Sensor.x_gy = medfilt1(Sensor.gy(:,1),7);
    Sensor.allBA=filtfilt(b, a, Sensor.all);
    
    Sensor.zGA = Sensor.all(:,3) - Sensor.allBA(:,3);
    [Sensor.tABA,Sensor.tA]=BAJT(Sensor.allBA,Sensor.all);
    
    %% get histogram
    outHist = [(histcounts((Sensor.zGA)', histCutOff.thresh{1,1}))./vectLength ...
        (histcounts((Sensor.ac(:,1))', histCutOff.thresh{1,2})) ./ vectLength ...
        (histcounts((Sensor.x_gy)', histCutOff.thresh{1,3}))./vectLength ...
        (histcounts((exp(Sensor.tABA))',histCutOff.thresh{1,4}))./vectLength];
    
    
    %% compare histogram to exemplar
    %method 1
    comparison=min(outHist,ExemplarDB(exemplar,:))
        comparison=min(outHist,copy)
        
score = -(1-(nansum(comparison(1,1:11))))^2 - (1-(nansum(comparison(1,12:22))))^2 - (1-(nansum(comparison(1,23:28))))^2 - (1-(nansum(comparison(1,29:30))))^2
    
    %method 2
    comparison=min(outHist,ExemplarDB(exemplar,:))./outHist
        comparison=min(outHist,copy)./outHist
    
%% Evaluating effectiveness of score against each exemplar

TestExemplars=Library.exemplars;
cutoff=0.95
result=[]
   for k=1:length(TestExemplars)
       for i=1:length(TestExemplars)
       
        comparison=min(TestExemplars(k,:),TestExemplars(i,:))./TestExemplars(k,:);
        controlcomparison=min(TestExemplars(k,:),TestExemplars(k,:))./TestExemplars(k,:);

         if nansum(comparison(1,1:11)) > cutoff*nansum(controlcomparison(1,1:11)) && nansum(comparison(12:22)) >  cutoff*nansum(controlcomparison(1,12:22)) && nansum(comparison(23:28))  >  cutoff*nansum(controlcomparison(1,23:28))  && nansum(comparison(29:30))  >  cutoff*nansum(controlcomparison(1,29:30)) 
            result(i,k)=true;
        else
            result(i,k)=false;
        end
   end
   end
   

    figure
    imagesc(result)
    
%% Evaluating effectiveness of score against each individual within cluster
  
 allclusterindivid = [];
 allclusterindividlabel = [];
 clusterlist=[];
  cutoff=0.5;
  row=0
for i=1:length(Library.clusters)
    clusterlist=cell2mat(Library.clusters(1,i));
    allclusterindivid=vertcat(allclusterindivid,clusterlist);
    allclusterindividlabel((row+1):(row+length(clusterlist(:,1))),1)=i;
    row=row+length(clusterlist(:,1));
end

result=[]
   for k=1:length(TestExemplars)
       for i=1:length(allclusterindivid)
       
        comparison=min(TestExemplars(k,:),allclusterindivid(i,:))./TestExemplars(k,:);
        controlcomparison=min(TestExemplars(k,:),TestExemplars(k,:))./TestExemplars(k,:);

        if nansum(comparison(1,1:11)) > cutoff*nansum(controlcomparison(1,1:11)) && nansum(comparison(12:22)) >  cutoff*nansum(controlcomparison(1,12:22)) && nansum(comparison(23:28))  >  cutoff*nansum(controlcomparison(1,23:28))  && nansum(comparison(29:30))  >  cutoff*nansum(controlcomparison(1,29:30)) 
            result(i,k)=true;
        else
            result(i,k)=false;
        end
        
   end
   end
   
   figure
   imagesc(result)
   
%sum up true instances in each cluster position
    effectiveness=[];
    for i=1:length(unique(allclusterindividlabel))
        loc=find(allclusterindividlabel==i);
        effectiveness(1,i)=sum(result(loc(1):loc(end),i))/length(loc);
    end

    figure
   plot(effectiveness)
    
%% Evaluating effectiveness of score against each individual within cluster within each feature column
  
 allclusterindivid = [];
 
 clusterlist=[];

  threshold = -0.05;
  row=0;
for i=1:length(Library.clusters)
    clusterlist=cell2mat(Library.clusters(1,i));
    allclusterindivid=vertcat(allclusterindivid,clusterlist);
    allclusterindividlabel((row+1):(row+length(clusterlist(:,1))),1)=i;
    row=row+length(clusterlist(:,1));
end

result=[]
   for k=1:length(TestExemplars)
       for i=1:length(allclusterindivid)
       
        comparison=min(TestExemplars(k,:),allclusterindivid(i,:));
        controlcomparison=min(TestExemplars(k,:),TestExemplars(k,:));
        
        score = -(1-(nansum(comparison(1,1:11))))^2 - (1-(nansum(comparison(1,12:22))))^2 - (1-(nansum(comparison(1,23:28))))^2 - (1-(nansum(comparison(1,29:30))))^2;
        if score > threshold
            result(i,k)=true;
        else
            result(i,k)=false;
        end
   end
   end
   
figure
imagesc(result)
% labeling each line in allclusterindivid with a cluster

    figure
    y=imagesc(result)

       
%sum up true instances in each cluster position
    effectiveness=[];
    for i=1:length(unique(allclusterindividlabel))
        loc=find(allclusterindividlabel==i);
        effectiveness(1,i)=sum(result(loc(1):loc(end),i))/length(loc);
    end

    figure
   plot(effectiveness)
    
   
 
%% look at distortion compared to evvery individ.
 
 SimMatrix=Clusters.sim;
 ExemplarID=Library.exemplarsIdx;
 sampleclusteressence=clusteressence;
 
  alldistortclusterindivid = [];
 alldistortclusterindividlabel = [];
 distortclusterlist=[];
  threshold = 0.5;
  row=0;
  columnordered=[];
  columnanalyzed=[];
  valueclusterslabel=[];
  columnorderedlabels=[];
  columnordereddatabase=[];
  columnorderedlabeldatabase=[];
for k=1:length(ExemplarID)
      columnordered=[];
  columnanalyzed=[];
    columnorderedlabels=[];
    columnanalyzed(:,1)=SimMatrix(:,ExemplarID(k,1));

    for i=1:length(ExemplarID)
            valueclusterslabel=[];
            valueclusters=[];
            
            valueclusters=columnanalyzed(find(sampleclusteressence(:,2)==i));
            valueclusterslabel((1:1:length(valueclusters)),1)=i;
            columnordered=vertcat(columnordered,valueclusters);
            columnorderedlabels=vertcat(columnorderedlabels,valueclusterslabel);

%         alldistortclusterindividlabel((row+1):(row+length(distortclusterlist(:,1))),1)=i;
%         row=row+length(distortclusterlist(:,1));
    end
                columnordereddatabase(:,k)=columnordered;
                columnorderedlabeldatabase(:,k)=columnorderedlabels;
                
end

figure
imagesc(columnordereddatabase)
colorbar
caxis([-0.003 0])

%ask what are the thresholds needed to include all members in cluster
figure
incountpercentage=[];
for i=1:length(columnordereddatabase(1,:))
        targetset=[];
        
        targetset=columnordereddatabase(allclusterindividlabel==i);
        cutoffset(i,1)=min(targetset(targetset<0));
        nonmemtargetset=columnordereddatabase(find(allclusterindividlabel~=i),i);

        
        %how many are still above threshold
        incountpercentage(i,1)=length(targetset(targetset>=cutoffset(i,1)))/length(targetset(targetset<0))*100;
        outcountpercentage(i,1)=length(nonmemtargetset(nonmemtargetset>=cutoffset(i,1)))/length(nonmemtargetset(nonmemtargetset<0))*100;
        
        subplot(10,6,i)
        imagesc(columnordereddatabase)
        colorbar
        caxis([cutoffset(i,1) 0])
        title(num2str(i))
end

figure
plot(incountpercentage,'b')
hold on
plot(outcountpercentage,'r')
%calculate base on prctile

figure
incountpercentage=[];

for i=1:length(columnordereddatabase(1,:))
        targetset=[];
        targetset=columnordereddatabase(find(allclusterindividlabel==i));
        cutoffset(i,1)=prctile(targetset(find(targetset<0)),10);
            
        %how many are still above threshold
        incountpercentage(i,1)=length(targetset(targetset>=cutoffset(i,1)))/length(targetset(targetset<0))*100;
        
        if i==1
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,(i:(i+1))))
            colorbar
            caxis([cutoffset(i,1) 0])
            title(num2str(i))
        elseif i==length(columnordereddatabase(1,:))
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,((i-1):i)))
            colorbar
            caxis([cutoffset(i,1) 0])
            title(num2str(i))
        else
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,((i-1):(i+1))))
            colorbar
            caxis([cutoffset(i,1) 0])
            title(num2str(i))
        end
end

figure
plot(incountpercentage)

%ask what are the thresohlds needed to cut off all non-members of cluster,
%then what is the resulting member percentage retained?

figure
outcountpercentage=[];
columnordereddatabase=vertcat(columnordereddatabase,columnordereddatabase(end,:));
for i=1:length(columnordereddatabase(1,:))
        nonmemtargetset=[];
        targetset=[];
        targetset=columnordereddatabase(find(allclusterindividlabel==i),i);
        nonmemtargetset=columnordereddatabase(find(allclusterindividlabel~=i),i);
        nonmemcutoffset(i,1)=max(nonmemtargetset(nonmemtargetset<0));
        
        %how many are still above threshold
        outcountpercentage(i,1)=length(targetset(targetset>=nonmemcutoffset(i,1)))/length(targetset(targetset<0))*100;
        
        
%         subplot(10,6,i)
%         imagesc(columnordereddatabase)
%         colorbar
%         caxis([nonmemcutoffset(i,1) 0])
%         title(num2str(i))

        if i==1
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,(i:(i+1))))
            colorbar
            caxis([nonmemcutoffset(i,1) 0])
            title(num2str(i))
        elseif i==length(columnordereddatabase(1,:))
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,((i-1):i)))
            colorbar
            caxis([nonmemcutoffset(i,1) 0])
            title(num2str(i))
        else
            subplot(10,6,i)
            imagesc(columnordereddatabase(:,((i-1):(i+1))))
            colorbar
            caxis([nonmemcutoffset(i,1) 0])
            title(num2str(i))
        end
end

figure
plot(outcountpercentage)


% calculate whether score is good for separating member from nonmember
    label=[];
    label=columnorderedlabeldatabase(:,1);
    
    columnorderedlabeldatabase(end,:)=[];

  reargroup=[11 12 18 46];
    rearmember=ismember(label, reargroup);
    sniffgroup=[39 41 51 55];
    sniffmember=ismember(label, sniffgroup);
    groomAgroup=[20 21 22 45];
    groomAmember=ismember(label, groomAgroup);
    groomBgroup=[56];
    groomBmember=ismember(label, groomBgroup);
    
    nongroupinterest=[];
    groupsofinterest=[];
    groupsofinterest=horzcat(reargroup, sniffgroup, groomAgroup, groomBgroup);
    allgroups=transpose(linspace(1,56,56));
    nongroupinterest=allgroups;
    nongroupinterest(groupsofinterest)=[];
    nongroupmember=ismember(label,nongroupinterest);


rows=6
columns=10
 figure
 cutoffset=[];
for i=1:length(columnordereddatabase(1,:))
    
     targetset=[];
     nonclusterandgroup=[];
     nonclusterandgroup=nongroupinterest;
     nonclusterandgroupmember=[];
     targetset=columnordereddatabase((find(label(:,1)==i)),i);
     cutoffset(i,1)=prctile(targetset(find(targetset<0)),50);
     
     
    nonclusterandgroup(nonclusterandgroup==i)=[];
    nonclusterandgroupmember=ismember(label,nonclusterandgroup);
        
    subtightplot(rows,columns,i,[0.03 0.009],[],[]);
%     scatter(transpose(linspace(1.05,1.05,(length(columnordereddatabase(find(label(:,1)~=i),i))))),columnordereddatabase(find(label~=i),i),'r.')
    scatter(transpose(linspace(1.05,1.05,(length(columnordereddatabase(find(nonclusterandgroupmember==1),i))))),(columnordereddatabase(find(nonclusterandgroupmember==1),i)),'r.')

%     boxplot(columnordereddatabase(:,i),'Colors','r')
    hold on
    scatter(transpose(linspace(1,1,(length(columnordereddatabase(find(label==i),i))))),(columnordereddatabase(find(label==i),i)),'b.')
    hold on
    scatter(transpose(linspace(1.1,1.1,(length(columnordereddatabase(find(rearmember==1)))))),(columnordereddatabase(find(rearmember==1),i)),'g.')
    hold on
    scatter(transpose(linspace(1.15,1.15,(length(columnordereddatabase(find(sniffmember==1)))))),(columnordereddatabase(find(sniffmember==1),i)),'k.')
    hold on
    scatter(transpose(linspace(1.2,1.2,(length(columnordereddatabase(find(groomAmember==1)))))),(columnordereddatabase(find(groomAmember==1),i)),'m.')
    hold on
    scatter(transpose(linspace(1.25,1.25,(length(columnordereddatabase(find(groomBmember==1)))))),(columnordereddatabase(find(groomBmember==1),i)),'c.')

    title(num2str(i))
    xlim([0 2])
    ylim([cutoffset(i,1) 0.0001])
end

%go from data point in percentile to histogram to see what the pattern is


%see what the behavior is on video
 
   %%

    y(i)=toc;
    i=i+1;
    time2(i,1)=y;
end

end




