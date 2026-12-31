# 13 runs: fcc cells per box edge (10 = 4000 atoms, 8 = 2048, 6 = 864) and random seed, four at a time. Then: python3 diffusion.py .
export OMP_NUM_THREADS=1
printf '%s\n' "10 1" "10 2" "10 3" "8 1" "8 2" "8 3" "8 4" "6 1" "6 2" "6 3" "6 4" "6 5" "6 6" | xargs -P 4 -L 1 sh -c 'lmp -in in.argon -var n $0 -var sd $1 -var eq 20000 -var pr 80000 -var npr 8000 -log log_$0_$1 > /dev/null 2> err_$0_$1'
echo done > DONE
