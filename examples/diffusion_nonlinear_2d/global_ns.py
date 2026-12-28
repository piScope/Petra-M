#
#
#  This model simulate an non-linear diffusion discussed in Larson's 
#  textbook chapter 9.
#
#
k1 = 100.0
k2 = 0.0

from petram.helper.variables import variable

@variable.array(shape=[2,2], dependency=['u'], grad=['u'])
def g_u(x, y, u=None, gradu=None):
    return 2*u*gradu
