"""Plan-view distance from a cable end to its nonlocal centerline."""
import numpy as np


def endpoint_clearance(points, *, local_exclusion_m=0.07, radius_m=0.05, cable_radius_m=0.0, reference_xy=None):
    """Check XY point-to-segment distance, excluding the connected last 7 cm.

    The last section is the cable directly attached to the connector. The
    remainder of the material is checked continuously along each segment,
    including a segment clipped at the exclusion boundary. Caller may supply
    either sampled points or points reconstructed from the live rods.
    """
    p=np.asarray(points,dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p)<3 or not np.isfinite(p).all():
        raise ValueError('INVALID_CABLE_CENTERLINE')
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
    arc=np.r_[0,np.cumsum(lengths)]
    cutoff=arc[-1]-local_exclusion_m
    if cutoff<=0 or not np.isfinite(cutoff):
        raise ValueError('CABLE_TOO_SHORT_FOR_LOCAL_EXCLUSION')
    n=int(np.searchsorted(arc,cutoff,side='right')-1)
    t=(cutoff-arc[n])/max(lengths[n],1e-12)
    prefix=np.vstack([p[:n+1],p[n]+t*(p[n+1]-p[n])])
    a=prefix[:-1,:2]; d=np.diff(prefix[:,:2],axis=0)
    center=p[-1,:2] if reference_xy is None else np.asarray(reference_xy,dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('INVALID_END_REFERENCE')
    denom=np.einsum('ij,ij->i',d,d)
    alpha=np.clip(np.einsum('ij,ij->i',center-a,d)/np.maximum(denom,1e-20),0,1)
    distances=np.linalg.norm(a+alpha[:,None]*d-center,axis=1)
    j=int(np.argmin(distances)); distance=float(distances[j])
    surface_distance=distance-float(cable_radius_m)
    return {'passed':bool(surface_distance>=radius_m),'minimum_nonlocal_xy_distance_m':distance,
            'minimum_nonlocal_cable_surface_xy_distance_m':surface_distance,
            'required_distance_m':float(radius_m),'connected_end_material_excluded_m':float(local_exclusion_m),
            'endpoint_xy_m':center.tolist(),'nearest_segment_index':j,
            'metric':'planar XY point-to-continuous-segment centerline distance; connected end section excluded'}
