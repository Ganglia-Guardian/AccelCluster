#include <mex.h>
#include <math.h>

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
	double *idx, *r, *s;
	int i, ifeat, Nfeat = mxGetM(prhs[2]);
	double emd = 0.0;	

	/* Get pointer to feature indeces. */
	idx   = mxGetPr(prhs[2]);
	r     = mxGetPr(prhs[0]);
	s     = mxGetPr(prhs[1]);

	/* Iterate over features. */
	for (ifeat = 0; ifeat < Nfeat; ifeat++) {
		/*mexPrintf("Feature %d: %d .. %d\n",ifeat,(int)idx[ifeat],(int)idx[ifeat+Nfeat]);*/

		mxArray *dp = mxCreateDoubleMatrix((int)idx[ifeat+Nfeat]-(int)idx[ifeat]+2,1,mxREAL);
		double *d = mxGetPr(dp);

		for (i = 1; i < mxGetM(dp); i++) {
			d[i] = (r[((int)idx[ifeat])-2+i] + d[i-1]) - s[((int)idx[ifeat])-2+i];
			emd += fabs(d[i]) / (mxGetM(dp)-2);
		}
		/*mexPrintf("emd = %.5f\n",emd);*/
		mxDestroyArray(dp);
	}

	/* Return EMD. */
	nlhs    = 1;
	plhs[0] = mxCreateDoubleScalar(emd/Nfeat);
}
