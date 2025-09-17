function [tABA, tA]=BAJT(n,z) 
tABA = sqrt((n(:,1).^2)+(n(:,2).^2)+(n(:,3).^2));
tA = sqrt((z(:,1).^2)+(z(:,2).^2)+(z(:,3).^2));
end

%total accel BA and total Accel output
% tABA = sqrt((n(:,1).^2)+(n(:,2).^2)+(n(:,3).^2));
% tA = sqrt((z(:,1).^2)+(z(:,2).^2)+(z(:,3).^2));
