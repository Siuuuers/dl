from PIL import Image
import numpy as np,json
from scipy.ndimage import map_coordinates,binary_dilation
from scipy.optimize import least_squares
from pathlib import Path
out=Path('/workspace/scratch/bcf185354db3/analysis-r116/independent-annotation')
records=[]
for fn,img,crop,approx in [('478284.jpg','new_000053',[591,0,790,61],[7.4,7.4,45,155]),('478285.jpg','new_000088',[686,424,898,488],[6.9,6.9,8,154])]:
 a=np.asarray(Image.open('/workspace/scratch/bcf185354db3/upload/'+fn)).astype(float)
 raw=np.asarray(Image.open('/workspace/scratch/f0caf40aa0bb/dl/data/images/val/'+img+'.png')).astype(float)
 r,g,b=a.transpose(2,0,1); colorful=(np.max(a,2)-np.min(a,2)>45)
 colorful=binary_dilation(colorful,iterations=8)
 yy,xx=np.mgrid[170:a.shape[0]-25:4,60:a.shape[1]-65:4]
 sel=~colorful[yy,xx]
 xx,yy=xx[sel],yy[sel]
 gray=raw.mean(2);target=a.mean(2)[yy,xx]
 def residual(p):
  x=(xx-p[2])/p[0]+crop[0]-.5
  y=(yy-p[3])/p[1]+crop[1]-.5
  return map_coordinates(gray,[y,x],order=1,mode='nearest')-target
 fit=least_squares(residual,approx,bounds=([5,5,-30,130],[9,9,80,180]),loss='soft_l1',f_scale=4,max_nfev=70)
 rec={'file':fn,'image':img,'source_crop':crop,'sx_sy_tx_ty':fit.x.tolist(),'n_samples':len(xx),'median_absolute_gray_error':float(np.median(np.abs(fit.fun))),'p95_absolute_gray_error':float(np.quantile(np.abs(fit.fun),.95)),'success':bool(fit.success),'mapping':'source_x=(screenshot_x-tx)/sx+crop_x0-0.5, source_y=(screenshot_y-ty)/sy+crop_y0-0.5'}
 records.append(rec);print(json.dumps(rec))
(out/'screenshot-registration.json').write_text(json.dumps(records,indent=2)+'\n')
