function [ StructData ] = findHistogramCutOffsOnlineJT(StructData)
%

%% Quick code

tic;for k=1:size(StructData.func,2);histLength = length(StructData.histCutOff.thresh{1,k})-2;if StructData.logflag(1,k)==1;histCutOffTemp = StructData.histCutOff.thresh{1,k}(1,2:end-1);if length(histCutOffTemp)<2;[AA,~] = histc(StructData.func{1,k},[-inf histCutOffTemp inf]);StructData.histCutOff.thresh{1,k} = [-inf exp(histCutOffTemp) inf];StructData.histCutOff.BB{1,k} = histCutOffTemp;StructData.histCutOff.AA{1,k} = (AA(1:end-1,1))';StructData.histCutOff.threshNr{1,k} = histLength+1;else;[AA,BB] = hist(StructData.func{1,k},histCutOffTemp);StructData.histCutOff.thresh{1,k} = [-inf exp(histCutOffTemp) inf];StructData.histCutOff.BB{1,k} = BB;StructData.histCutOff.AA{1,k} = AA;StructData.histCutOff.threshNr{1,k} = histLength+1;end;else;histCutOffTemp = StructData.histCutOff.thresh{1,k}(1,2:end-1);[AA,BB] = hist(StructData.func{1,k},histCutOffTemp);StructData.histCutOff.thresh{1,k} = [-inf histCutOffTemp inf];StructData.histCutOff.BB{1,k} = BB;StructData.histCutOff.AA{1,k} = AA;StructData.histCutOff.threshNr{1,k} = histLength+1;end;end;toc



%% Original code
%   This function calculates histogram thresholds for the findFeatures
%   function
%   
%
%       Input Variables:
%       Option -> Type of histogram Threshold calculation
%                 1 - Otsu segmentation
%                 2 - Generic histogram binning (defalut 10 bins)
%                 3 - Hardcoded (predefined) thresholds.
%
%
% (C) Vitor B. Paix?o, 2017
%     Champalimaud Research

% ver 2.1 - altered for updated hardcoded thresholds. jan 2018
% ver 2.0 - altered log flag thresholds on the generic option


% 
% if option==1
%     
%     for k=1:size(StructData.func,2)
%         
%         [AA,BB] = hist(StructData.func{1,k},StructData.histCutOff.BB{1,k});
%         [tt ~ ] = otsu(AA,StructData.histCutOff.threshNr{1,k});
%         
%         if StructData.logflag(1,k)==1 % function his log transformed
%             StructData.histCutOff.thresh{1,k} = [-Inf exp(BB(round(tt))) Inf];
%             StructData.histCutOff.AA{1,k} = AA;
%         else
%             StructData.histCutOff.thresh{1,k} =                                                                                                                                          [-Inf BB(round(tt)) Inf];
%             StructData.histCutOff.AA{1,k} = AA;
%             
%         end
%     end
%             
% elseif option==2
%     
%     histLength = 10;
%     for k=1:size(StructData.func,2)
%         
%         if StructData.logflag(1,k)==1 % function is log transformed
%             
%             histCutOffTemp = StructData.histCutOff.BB{1,k}(1,:);
%             histCutOffTemp = [linspace(min(histCutOffTemp),-6,round(0.3*histLength)) linspace(-5,max(histCutOffTemp),round(0.7*histLength))] ;            
%             %histCutOffTemp = linspace(min(histCutOffTemp),max(histCutOffTemp),histLength);
%             [AA,BB] = hist(StructData.func{1,k},histCutOffTemp);
%             
%             StructData.histCutOff.thresh{1,k} = [-inf exp(histCutOffTemp) inf];
%             StructData.histCutOff.BB{1,k} = BB;
%             StructData.histCutOff.AA{1,k} = AA;
%             StructData.histCutOff.threshNr{1,k} = length(StructData.histCutOff.thresh{1,k})-1;
%         else
%             
%             histCutOffTemp = StructData.histCutOff.BB{1,k}(1,:);
%             histCutOffTemp = linspace(min(histCutOffTemp),max(histCutOffTemp),histLength);
%             [AA,BB] = hist(StructData.func{1,k},histCutOffTemp);
%             
%             StructData.histCutOff.thresh{1,k} = [-inf histCutOffTemp inf];
%             StructData.histCutOff.BB{1,k} = BB;
%             StructData.histCutOff.AA{1,k} = AA;
%             StructData.histCutOff.threshNr{1,k} = length(StructData.histCutOff.thresh{1,k})-1;
%         end
%     end
    
% elseif option==3 % hardcoded

tic
    for k=1:size(StructData.func,2)
        histLength = length(StructData.histCutOff.thresh{1,k})-2;
        if StructData.logflag(1,k)==1 % function is log transformed
            
            histCutOffTemp = StructData.histCutOff.thresh{1,k}(1,2:end-1); %correction of 2:end-1
            %[AA,BB] = hist(StructData.func{1,k},histCutOffTemp);
            if length(histCutOffTemp)<2
                [AA,~] = histc(StructData.func{1,k},[-inf histCutOffTemp inf]);
                StructData.histCutOff.thresh{1,k} = [-inf exp(histCutOffTemp) inf];
                StructData.histCutOff.BB{1,k} = histCutOffTemp;
                StructData.histCutOff.AA{1,k} = (AA(1:end-1,1))';
                StructData.histCutOff.threshNr{1,k} = histLength+1;
                
            else
                [AA,BB] = hist(StructData.func{1,k},histCutOffTemp);
                StructData.histCutOff.thresh{1,k} = [-inf exp(histCutOffTemp) inf];
                StructData.histCutOff.BB{1,k} = BB;
                StructData.histCutOff.AA{1,k} = AA;
                StructData.histCutOff.threshNr{1,k} = histLength+1;
            end            

        else
            
            histCutOffTemp = StructData.histCutOff.thresh{1,k}(1,2:end-1);
            [AA,BB] = hist(StructData.func{1,k},histCutOffTemp);
            
            StructData.histCutOff.thresh{1,k} = [-inf histCutOffTemp inf];
            StructData.histCutOff.BB{1,k} = BB;
            StructData.histCutOff.AA{1,k} = AA;
            StructData.histCutOff.threshNr{1,k} = histLength+1;
        end
    end
    toc


% end

