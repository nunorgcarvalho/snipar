from numba import njit, prange
import numpy as np
from os import path
import snipar
from snipar.utilities import make_id_dict
from snipar.gtarray import gtarray

@njit
def pos_to_cM(pos,boundaries, cM_pos):
    cM_out = np.zeros((pos.shape[0]), dtype=np.float64)
    cM_out[...] = np.nan
    current_seg = 0
    for i in range(pos.shape[0]):
        if boundaries[cM_pos.shape[0]] > pos[i] >= boundaries[0]:
            unmapped = True
            while unmapped:
                if boundaries[current_seg + 1] > pos[i] >= boundaries[current_seg]:
                    cM_out[i] = cM_pos[current_seg]
                    unmapped = False
                else:
                    current_seg += 1
    return cM_out

def decode_map_from_pos(chrom,pos):
    decode_map_path = path.join(path.dirname(snipar.__file__), f'util_data/decode_map/chr_{chrom}.gz')
    map = np.loadtxt(decode_map_path, dtype=float, skiprows=1)
    boundaries = np.hstack((np.array(map[0, 0], dtype=np.int_),np.array(map[:, 1], dtype=np.int_)))
    return pos_to_cM(pos, boundaries, map[:, 2])

def _chrom_labels_match(values, chrom):
    chrom_values = np.array(values, dtype=str)
    chrom = str(chrom)
    valid = {chrom, 'chr'+chrom}
    if chrom.startswith('chr'):
        valid.add(chrom[3:])
    else:
        valid.add('chr'+chrom)
    return np.array([value in valid for value in chrom_values], dtype=bool)

def resolve_map_path(mapfile, chrom=None):
    if chrom is None or '@' not in str(mapfile):
        if path.exists(mapfile):
            return mapfile
        raise(ValueError(str(mapfile)+' not found'))
    mapfile = str(mapfile)
    prefix, suffix = mapfile.split('@', 1)
    candidates = [prefix + str(chrom) + suffix]
    if suffix == '':
        candidates.append(prefix + str(chrom) + '.txt')
    for candidate in candidates:
        if path.exists(candidate):
            return candidate
    raise(ValueError('Genetic map file not found for chromosome '+str(chrom)+' using pattern '+str(mapfile)))

def read_mapfile(mapfile, chrom=None):
    mapfile_chr = resolve_map_path(mapfile, chrom=chrom)
    map_file = open(mapfile_chr,'r')
    map_header = map_file.readline()
    map_header = np.array(map_header.split(' '))
    map_header[len(map_header)-1] = map_header[len(map_header)-1].split('\n')[0]
    map_file.close()
    if not ('pposition' in map_header and 'gposition' in map_header):
        raise(ValueError('Map file must contain columns pposition and gposition'))
    bp_pos = np.loadtxt(mapfile_chr,usecols = np.where(map_header=='pposition')[0][0], dtype=int, skiprows =1)
    cm_pos = np.loadtxt(mapfile_chr,usecols = np.where(map_header=='gposition')[0][0], dtype=float, skiprows =1)
    chrom_columns = ['chromosome', 'chrom', 'chr']
    chrom_column = [column for column in chrom_columns if column in map_header]
    if chrom is not None and len(chrom_column) > 0:
        chrom_values = np.loadtxt(mapfile_chr, usecols=np.where(map_header==chrom_column[0])[0][0], dtype=str, skiprows=1)
        chrom_index = _chrom_labels_match(chrom_values, chrom)
        if np.sum(chrom_index) == 0:
            raise(ValueError('No entries found in '+str(mapfile_chr)+' for chromosome '+str(chrom)))
        bp_pos = bp_pos[chrom_index]
        cm_pos = cm_pos[chrom_index]
    return mapfile_chr, bp_pos, cm_pos


# Read header of mapfile
def get_map_positions(mapfile,gts,chrom=None,min_map_prop = 0.5):
    mapfile_chr, bp_pos, cm_pos = read_mapfile(mapfile, chrom=chrom)
    if bp_pos.shape[0] == 0:
        raise(ValueError('Map file contains no entries'))
    # Check for NAs
    if np.sum(np.isnan(cm_pos)) > 0:
        raise (ValueError('Map cannot have NAs'))
    if np.min(cm_pos) < 0:
        raise (ValueError('Map file cannot have negative values'))
    if np.var(cm_pos) == 0:
        raise (ValueError('Map file has no variation'))
    # Check ordering
    ordered_map = np.sort(cm_pos)
    if np.array_equal(cm_pos, ordered_map):
        pass
    else:
        raise (ValueError('Map not monotonic. Please make sure input is ordered correctly'))
    ordered_bp = np.sort(bp_pos)
    if not np.array_equal(bp_pos, ordered_bp):
        raise (ValueError('Physical positions in map are not monotonic. Please make sure input is ordered correctly'))
    # Check scale
    if np.max(cm_pos) > 5000:
        raise (ValueError('Maximum value of map too large'))
    # Find positions of SNPs in map file
    map = np.zeros((gts.shape[1]),dtype=float)
    map[:] = np.nan
    in_map_range = np.logical_and(gts.pos >= bp_pos[0], gts.pos <= bp_pos[-1])
    # Check if we have at least 50% of SNPs in map range
    prop_in_map = np.mean(in_map_range)
    if prop_in_map < min_map_prop:
        raise(ValueError('Only '+str(round(100*prop_in_map))+'% of SNPs fall within the genetic map range in '+mapfile_chr+'. Need at least '+str(round(100*min_map_prop))+'%'))
    print('Found '+str(round(100*prop_in_map))+'% of SNPs within the genetic map range in '+mapfile_chr)
    # Interpolate map values for SNPs that fall within the map range
    map[in_map_range] = np.interp(gts.pos[in_map_range], bp_pos, cm_pos)
    if prop_in_map < 1:
        print('Linearly interpolating genetic map for SNPs within the input map range')
    return map

def map_from_bed(bedfile, chrom):
    bimfile = bedfile.split('.bed')[0]+'.bim'
    print('Attempting to read map from ' + bimfile)
    bim = np.loadtxt(bimfile, usecols=(1,2,3), dtype=str)
    bim_map = np.array(bim[:,1],dtype=float)
    bim_pos = np.array(bim[:,2],dtype=int)
    # Check for NAs
    if np.var(bim_map) == 0:
        print('Map information not found in bim file.')
        print('Using default map (decode sex averaged map on GRCh38 coordinates)')
        map = decode_map_from_pos(chrom, bim_pos)
        pc_mapped = str(round(100*(1-np.mean(np.isnan(map))),2))
        print('Found map positions for '+str(pc_mapped)+'% of SNPs')
    else:
        if np.sum(np.isnan(bim_map)) > 0:
            raise (ValueError('Map cannot have NAs'))
        if np.min(bim_map) < 0:
            raise (ValueError('Map file cannot have negative values'))
        # Check ordering
        ordered_map = np.sort(bim_map)
        if np.array_equal(bim_map, ordered_map):
            pass
        else:
            raise (ValueError('Map not monotonic. Please make sure input is ordered correctly'))
        # Check scale
        if np.max(bim_map) > 500:
            raise (ValueError('Maximum value of map too large'))
        map = bim_map
        print('Read map from bim file')
    return bim[:,0], map
