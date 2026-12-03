# AI use: Edited by Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026. Claude replaced the single
# load_op_library line with code that picks the library built for this machine (tf_grouping_so_<machine>.so, e.g.
# tf_grouping_so_x86_64.so for a WSL PC) and falls back to the original tf_grouping_so.so (the Jetson build).
# Everything else is the original Contact-GraspNet / PointNet++ code. Not yet tested on hardware by the author.
from __future__ import print_function
try:
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
except:
    import tensorflow as tf
from tensorflow.python.framework import ops
import sys
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
# --- Gungnir: load the library built for THIS machine ------------------------------------------------------------
import platform  # platform.machine() -> "x86_64" on the PC (WSL), "aarch64" on the Jetson
# Machine-specific build, e.g. tf_grouping_so_x86_64.so (made by compile_tf_ops.sh on a non-Jetson computer).
_SO_MACHINE = os.path.join(BASE_DIR, 'tf_grouping_so_%s.so' % platform.machine())
# Original file name: the Jetson (aarch64) build committed to the repo.
_SO_DEFAULT = os.path.join(BASE_DIR, 'tf_grouping_so.so')
# On a non-Jetson computer the Jetson build cannot load, so fail with a clear hint instead of a cryptic ELF error.
if not os.path.exists(_SO_MACHINE) and platform.machine() != 'aarch64':
    raise ImportError('%s not found. Build it first:  bash compile_tf_ops.sh  (in the Gungnir folder)' % _SO_MACHINE)
# Prefer the machine-specific file; otherwise (on the Jetson) use the original file.
grouping_module=tf.load_op_library(_SO_MACHINE if os.path.exists(_SO_MACHINE) else _SO_DEFAULT)
def query_ball_point(radius, nsample, xyz1, xyz2):
    '''
    Input:
        radius: float32, ball search radius
        nsample: int32, number of points selected in each ball region
        xyz1: (batch_size, ndataset, 3) float32 array, input points
        xyz2: (batch_size, npoint, 3) float32 array, query points           
    Output:
        idx: (batch_size, npoint, nsample) int32 array, indices to input points
        pts_cnt: (batch_size, npoint) int32 array, number of unique points in each local region
    '''
    #return grouping_module.query_ball_point(radius, nsample, xyz1, xyz2)
    return grouping_module.query_ball_point(xyz1, xyz2, radius, nsample)
ops.NoGradient('QueryBallPoint')
def select_top_k(k, dist):
    '''
    Input:
        k: int32, number of k SMALLEST elements selected
        dist: (b,m,n) float32 array, distance matrix, m query points, n dataset points
    Output:
        idx: (b,m,n) int32 array, first k in n are indices to the top k
        dist_out: (b,m,n) float32 array, first k in n are the top k
    '''
    return grouping_module.selection_sort(dist, k)
ops.NoGradient('SelectionSort')
def group_point(points, idx):
    '''
    Input:
        points: (batch_size, ndataset, channel) float32 array, points to sample from
        idx: (batch_size, npoint, nsample) int32 array, indices to points
    Output:
        out: (batch_size, npoint, nsample, channel) float32 array, values sampled from points
    '''
    return grouping_module.group_point(points, idx)
@tf.RegisterGradient('GroupPoint')
def _group_point_grad(op, grad_out):
    points = op.inputs[0]
    idx = op.inputs[1]
    return [grouping_module.group_point_grad(points, idx, grad_out), None]

def knn_point(k, xyz1, xyz2):
    '''
    Input:
        k: int32, number of k in k-nn search
        xyz1: (batch_size, ndataset, c) float32 array, input points
        xyz2: (batch_size, npoint, c) float32 array, query points
    Output:
        val: (batch_size, npoint, k) float32 array, L2 distances
        idx: (batch_size, npoint, k) int32 array, indices to input points
    '''
    b = xyz1.get_shape()[0]
    n = xyz1.get_shape()[1]
    c = xyz1.get_shape()[2]
    m = xyz2.get_shape()[1]
    print(b, n, c, m)
    print(xyz1, (b,1,n,c))
    xyz1 = tf.tile(tf.reshape(xyz1, (b,1,n,c)), [1,m,1,1])
    xyz2 = tf.tile(tf.reshape(xyz2, (b,m,1,c)), [1,1,n,1])
    print(xyz1.shape, xyz2.shape)
    dist = tf.reduce_sum((xyz1-xyz2)**2, -1)
    print(dist.shape, k)
    
    outi, out = select_top_k(k, dist)
    idx = tf.slice(outi, [0,0,0], [-1,-1,k])
    val = tf.slice(out, [0,0,0], [-1,-1,k])
    print(idx, val)
    #val, idx = tf.nn.top_k(-dist, k=k) # ONLY SUPPORT CPU
    return val, idx

if __name__=='__main__':
    knn=True
    import numpy as np
    import time
    np.random.seed(100)
    pts = np.random.random((32,512,64)).astype('float32')
    tmp1 = np.random.random((32,512,3)).astype('float32')
    print(tmp1[0,0,:])
    tmp2 = np.random.random((32,128,3)).astype('float32')
    with tf.device('/gpu:0'):
        points = tf.constant(pts)
        xyz1 = tf.constant(tmp1)
        xyz2 = tf.constant(tmp2)
        radius = 0.1 
        nsample = 2
        if knn:
            dists, idx = knn_point(nsample, xyz1, xyz2)
            grouped_points = group_point(points, idx)
            print('here')
        else:
            idx, pts_cnt = query_ball_point(radius, nsample, xyz1, xyz2)
            index_sum = tf.where(tf.reduce_sum(idx, axis=2)>0)
            print(index_sum.shape, idx.shape)
            tf.gather_nd(idx, index_sum)
            grouped_points = group_point(xyz1, idx)
            #grouped_points_grad = tf.ones_like(grouped_points)
            #points_grad = tf.gradients(grouped_points, points, grouped_points_grad)
    with tf.Session('') as sess:
        now = time.time() 
        print(now)
        for _ in range(1):
            ret, d,idcs = sess.run([grouped_points, dists, idx])
            print(d[0,5,:2])
            print(ret[0])
            print(idcs[0])
            print(idcs.shape,ret.shape, ret.dtype)
            print(d)
        print(time.time() - now)
        # print(ret)
    
    
