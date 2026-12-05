import torch
import torch.distributed as dist

def binarytree_broadcast(tensor, root=0):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    '''
    binary tree: relabel ranks so the root is 0 (virtual rank).
    virtual rank v has parent (v - 1) // 2 and children 2v + 1, 2v + 2.
    each rank receives from its parent, then forwards to its children
    '''

    vrank = (rank - root) % world_size

    # Receive the data from our parent (the root already has it)
    if vrank != 0:
        parent = ((vrank - 1) // 2 + root) % world_size
        recv_req = dist.irecv(
            tensor,
            src=parent
        )
        recv_req.wait()

    # Forward the data to our children
    send_reqs = []
    for child_vrank in (2 * vrank + 1, 2 * vrank + 2):
        if child_vrank < world_size:
            child = (child_vrank + root) % world_size
            send_reqs.append(dist.isend(
                tensor,
                dst=child
            ))

    # Wait for communication to finish
    for req in send_reqs:
        req.wait()

    return tensor

def binomialtree_broadcast(tensor, root=0):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    '''
    binomial tree: in round k, every rank that has the data sends it to the rank 2^k away,
    so the number of ranks with the data doubles each round.
    virtual rank v receives from v minus its lowest set bit, then sends to v + 2^j
    for every 2^j smaller than that bit
    '''

    vrank = (rank - root) % world_size

    # Find our parent: clear the lowest set bit of our virtual rank
    mask = 1
    while mask < world_size:
        if vrank & mask:
            parent = ((vrank - mask) + root) % world_size
            recv_req = dist.irecv(
                tensor,
                src=parent
            )
            recv_req.wait()
            break
        mask <<= 1

    # Send to our children, largest subtree first
    mask >>= 1
    while mask > 0:
        child_vrank = vrank + mask
        if child_vrank < world_size:
            child = (child_vrank + root) % world_size
            send_req = dist.isend(
                tensor,
                dst=child
            )
            send_req.wait()
        mask >>= 1

    return tensor
