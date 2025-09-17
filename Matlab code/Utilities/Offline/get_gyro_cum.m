function [ gyr_cum ] = get_gyro_cum( gyroData )
%Get Gyroscope Cumulative feature 
%
%   This function computes the gyroscope cumulative sum as in Andreas paper
%
%

%% Get gyroscope. This function computes the gyroscope cumulative sum as in Andreas paper
%gyr = Sensor.gyro.y;
gyr = gyroData;
gyr_cum = zeros(1,length(gyr));
gyr_cum(1) = gyr(1);
for i = 2:length(gyr)
    if (gyr(i-1) > 0) && (gyr(i)>0)
        gyr_cum(i) = gyr_cum(i-1) + gyr(i);
    elseif (gyr(i-1) < 0) && (gyr(i)<0)
        gyr_cum(i) = gyr_cum(i-1) + gyr(i);
    else
        gyr_cum(i) = gyr(i);
    end
end
gyr_cum = gyr_cum';

end
