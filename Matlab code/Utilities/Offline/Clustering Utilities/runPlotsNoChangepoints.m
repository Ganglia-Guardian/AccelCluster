%
%
% This script can plot Results from a single session.
% ex: load(session_1_out.mat);
% 
%


%% Variables from results file...
session=1;
winChangePts = Matrix.winChangePts;
apClusters = Clusters.idx;
winVectors = Matrix.binSize;

%% -------------------------------------------------------
%  Plotting thresholds
figure(3);
hFig = figure(100 + session);
set(hFig, 'Position', [0,0, 1400, 800])
savefig('Figure 3_thresholds.fig');
%-------------------------------------------------------

featureNr = length(StructData.histCutOff.threshNr);
logFlag = StructData.logflag;
plotIdx = 1:2:featureNr*2;
for jj=1:featureNr
    
    if logFlag(1,jj)==0
        tempPlotFunc = StructData.func{1,jj};
        subplot(featureNr,2,plotIdx(jj))
        
        plot(tempPlotFunc,'k', 'LineWidth',1.0);
        cut_points = StructData.histCutOff.thresh{1,jj};
        line1a = [0 size(tempPlotFunc,1)];
        
        hold on
        
        for i=1:size(cut_points,2)-1
        lineTmp = [cut_points(1,i+1) cut_points(1,i+1)];
        line(line1a,lineTmp,'Marker','.','LineStyle','-.','Color','r')
        end
        title(['Feature ' num2str(jj)])
        xlim([0 size(tempPlotFunc,1)]);
        %ylim([min(StructData.histCutOff.BB{1,jj}) max(StructData.histCutOff.BB{1,jj})]);
    
    else %function with log transformation
        
        tempPlotFunc = exp(StructData.func{1,jj});
        subplot(featureNr,2,plotIdx(jj))
        
        plot(tempPlotFunc,'k', 'LineWidth',1.0);
        cut_points = StructData.histCutOff.thresh{1,jj};
        line1a = [0 size(tempPlotFunc,1)];
        
        hold on
        
        for i=1:size(cut_points,2)-1
        lineTmp = [cut_points(1,i+1) cut_points(1,i+1)];
        line(line1a,lineTmp,'Marker','.','LineStyle','-.','Color','r')
        end
        title(['Feature ' num2str(jj)])
        xlim([0 size(tempPlotFunc,1)]);
        %ylim([min(exp(StructData.histCutOff.BB{1,jj})) max(exp(StructData.histCutOff.BB{1,jj}))]);
        
    end
end

%-------------------------------------------------------
%  Plotting distributions with thresholds
t=1;
load('MyColormaps','myCmap');
plotIdx = 2:2:featureNr*2;
for jj=1:featureNr
    
    if logFlag(1,jj)==0
        subplot(featureNr,2,plotIdx(jj))
        
        plot(StructData.histCutOff.BB{1,jj}, StructData.histCutOff.AA{1,jj}./(sum(StructData.histCutOff.AA{1,jj})),...
            'Color', myCmap(1+(t-1)*5,:), 'LineWidth',2.0);
        cut_points = StructData.histCutOff.thresh{1,jj};
        line1a = [0 max(StructData.histCutOff.AA{1,jj})./(sum(StructData.histCutOff.AA{1,jj}))];
        
        hold on
        for i=1:size(cut_points,2)-1
            lineTmp = [cut_points(1,i+1) cut_points(1,i+1)];
            line(lineTmp,line1a,'Marker','.','LineStyle','-.','Color', myCmap(1+(t-1)*5,:))
        end
        title(['Feature ' num2str(jj)])
        
    else % function with log transformation
        
        subplot(featureNr,2,plotIdx(jj))
        
        if length(StructData.histCutOff.BB{1,jj})<2
            plotBB = [(min(StructData.func{1,jj})+StructData.histCutOff.BB{1,jj})/2 ...
                      (max(StructData.func{1,jj})+StructData.histCutOff.BB{1,jj})/2];
            bar(plotBB, StructData.histCutOff.AA{1,jj}./(sum(StructData.histCutOff.AA{1,jj})),...
                 'FaceColor', [0.8 0.8 0.8],'EdgeColor','none','LineWidth',2.0);
            hold on
                  
            plot(plotBB, StructData.histCutOff.AA{1,jj}./(sum(StructData.histCutOff.AA{1,jj})),...
                'Color', myCmap(1+(t-1)*5,:), 'LineWidth',2.0);
            cut_points = log(StructData.histCutOff.thresh{1,jj});
            line1a = [0 max(StructData.histCutOff.AA{1,jj})./(sum(StructData.histCutOff.AA{1,jj}))];


            for i=1:size(cut_points,2)-1
                lineTmp = [cut_points(1,i+1) cut_points(1,i+1)];
                line(lineTmp,line1a,'Marker','.','LineStyle','-.','Color',myCmap(1+(t-1)*5,:))
            end


        else
            plot(StructData.histCutOff.BB{1,jj}, StructData.histCutOff.AA{1,jj}./(sum(StructData.histCutOff.AA{1,jj})),...
                'Color', myCmap(1+(t-1)*5,:), 'LineWidth',2.0);
            
            cut_points = log(StructData.histCutOff.thresh{1,jj});
            line1a = [0 max(StructData.histCutOff.AA{1,jj})./(sum(StructData.histCutOff.AA{1,jj}))];
            hold on
            for i=1:size(cut_points,2)-1
                lineTmp = [cut_points(1,i+1) cut_points(1,i+1)];
                line(lineTmp,line1a,'Marker','.','LineStyle','-.','Color', myCmap(1+(t-1)*5,:))
            end
        end
        
        title(['Feature ' num2str(jj)])
    end
        
end


%% -------------------------------------------------------
% plotting clusters...takes awhile 
load('MyColormaps','myCmap')
myCmap(128,:) = [0 0 0];
%[tempName,~] = textscan(vars.filename, '%s %s', 'delimiter','_');
%%-------------------------------

a = StructData.func{1,1};
figure(4);
hFig2 = figure(1000 + session);
set(hFig2, 'Position', [0,0, 2200, 500])

axisPlot = 1:size(a,1);
startCHG = ones(1,size(winChangePts,1));

subplot(5,1,1:4)
plot(axisPlot,a,'r'); hold on
plot(StructData.func{1,2},'k');

legend(vars.labels{1,1},vars.labels{1,2});
title(['Session ' num2str(session)] );
box off;
xlim([0 length(axisPlot)])

tempClustPlot = unique(apClusters);
for i=1:length(tempClustPlot)
    temp = nan(1,size(apClusters,1));
    temp(apClusters == tempClustPlot(i)) = 1; 
    
    % color number from colormap
    if tempClustPlot(i) ~= 100 && tempClustPlot(i) < 128
        colorIndx = tempClustPlot(i);
    else
        colorIndx = 128;
    end
    
    subplot(5,1,5)
    bar(1:size(apClusters,1),temp, 'FaceColor', myCmap(colorIndx,:),'EdgeColor','none','BarWidth',1);
    hold on
end
title(['Clusters - ' num2str(length(tempClustPlot))]);
box off;
xlim([1 size(apClusters,1)])
set(gca,'XTick',[],'YTick', [])
savefig('Figure 4_clusters.fig');


