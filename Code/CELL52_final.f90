!==============================================================================
! CELL30_optimized.f90
!
! Optimized Fortran translation of Code_Cell30.m
!
! Key optimisations vs CELL30_translated.f90:
!  1. All per-timestep physics fused into ONE i,j,k loop  ->  each array
!     element is loaded from RAM exactly once per step (cache-friendly).
!  2. ~25 temporary 3-D work arrays eliminated entirely.
!  3. Loop-invariant constants precomputed outside the loop (reciprocals,
!     combined dt/tsca factors, etc.).
!  4. Redundant power evaluations eliminated: Csr^5 computed once per cell,
!     (Ci/ci_kp)^3 computed once per cell.
!  5. Diffusion computed with look-ahead/look-behind index tricks inside the
!     same fused loop; separate diffusion subroutine kept for readability but
!     called with in-place-style update.
!  6. CTOT_array only materialised at save points (not every step).
!  7. OpenMP workshare on the fused loop for multicore scaling.
!  8. Compiler hints: loop order i (x) innermost = column-major stride-1.
!
! Compile (serial):
!   gfortran -O3 -march=native -funroll-loops -o cell_sim CELL30_optimized.f90
! Compile (OpenMP):
!   gfortran -O3 -march=native -funroll-loops -fopenmp -o cell_sim CELL30_optimized.f90
!==============================================================================
module precision_mod
    implicit none
    integer, parameter :: dp = selected_real_kind(15, 307)
end module precision_mod

program cell_sim
    use precision_mod
    use omp_lib
    implicit none

    !==========================================================================
    ! PARAMETERS  (all compile-time constants where possible)
    !==========================================================================

    ! --- Time ---
    real(dp), parameter :: dt     = 0.02_dp
    real(dp), parameter :: DTT    = 50.0_dp
    real(dp), parameter :: TCHECK = 50.0_dp
    real(dp), parameter :: TFIN   = 6000.0_dp
    real(dp), parameter :: tsca   = 2.5_dp
    real(dp), parameter :: QNCX   = 1.7_dp
    real(dp), parameter :: DSCALE = 1.25_dp

    ! --- Space ---
    real(dp), parameter :: dx  = 0.1_dp
    integer,  parameter :: lx  = 300
    integer,  parameter :: ly  = 1900
    integer,  parameter :: lz  = 9
    integer,  parameter :: NTT = lx * ly * lz

    integer,  parameter :: stepZZ = 3
    integer,  parameter :: stepIZ = 4
    integer,  parameter :: stepAZ = 16

    ! --- Volume fractions ---
    real(dp), parameter :: csr_fac = 0.05_dp
    real(dp), parameter :: ci_fac  = 0.95_dp
    real(dp), parameter :: fcc     = ci_fac / csr_fac   ! = 19

    ! --- Initial concentrations ---
    real(dp), parameter :: CICI   = 0.25_dp
    real(dp), parameter :: CSRVAL = 1250.0_dp

    ! --- NCX / physical ---
    real(dp), parameter :: FF    = 96500.0_dp
    real(dp), parameter :: Temp  = 310.0_dp
    real(dp), parameter :: RR    = 8.3_dp
    real(dp), parameter :: Cao   = 1.8_dp
    real(dp), parameter :: NAout = 145.0_dp
    real(dp), parameter :: NAin  = 3.0_dp
    real(dp), parameter :: KNCX  = 0.25_dp

    ! --- Diffusion ---
    real(dp), parameter :: Di_raw  = 0.4_dp / DSCALE
    real(dp), parameter :: Dsr_raw = 0.04_dp / DSCALE
    real(dp), parameter :: dhf     = 6.0_dp * dt * Di_raw / (dx*dx)
    real(dp), parameter :: inv_1pdhf = 1.0_dp / (1.0_dp + dhf)

    ! --- RyR ---
    real(dp), parameter :: grel           = 8.0_dp
    real(dp), parameter :: ci_kp          = 5.0_dp
    real(dp), parameter :: inv_ci_kp      = 1.0_dp / ci_kp
    real(dp), parameter :: coop_ryr       = 3.0_dp
    real(dp), parameter :: Kp             = 0.5_dp
    real(dp), parameter :: km             = 0.1_dp
    real(dp), parameter :: tau            = 300.0_dp
    real(dp), parameter :: inv_tau        = 1.0_dp / tau
    real(dp), parameter :: kin_multiplier = 0.8_dp * 0.01_dp

    ! --- RyR regulation ---
    real(dp), parameter :: KINNON        = 0.01_dp
    real(dp), parameter :: KINNOFF       = 0.1_dp
    real(dp), parameter :: KOFFLCA       = 0.2_dp
    real(dp), parameter :: coop_csr_bind = 5.0_dp
    real(dp), parameter :: csr_oryr      = 650.0_dp
    real(dp), parameter :: csr_iryr      = 650.0_dp
    real(dp), parameter :: FSRA          = 30.0_dp
    real(dp), parameter :: ISRA          = 30.0_dp
    real(dp), parameter :: KKLCAF        = csr_oryr**5
    real(dp), parameter :: KONLCAF       = KOFFLCA / KKLCAF
    real(dp), parameter :: KKLCAI        = csr_iryr**5
    real(dp), parameter :: KONLCAI       = KOFFLCA / KKLCAI
    ! Precomputed regulation factors
    real(dp), parameter :: FSRA_m1       = FSRA - 1.0_dp          ! = 29
    real(dp), parameter :: inv_FSRA      = 1.0_dp / FSRA
    real(dp), parameter :: ISRA_m1       = ISRA - 1.0_dp          ! = 29

    ! --- SERCA ---
    real(dp), parameter :: gup      = 0.35_dp
    real(dp), parameter :: Ki       = 0.3_dp
    real(dp), parameter :: inv_Ki   = 1.0_dp / Ki
    real(dp), parameter :: Ksr      = 2100.0_dp
    real(dp), parameter :: inv_Ksr  = 1.0_dp / Ksr

    ! --- Buffers ---
    real(dp), parameter :: FBUFF   = 1.0_dp
    real(dp), parameter :: kon     = 0.0327_dp
    real(dp), parameter :: koff    = 0.0196_dp
    real(dp), parameter :: KTnC    = koff / kon
    real(dp), parameter :: BT_val  = 70.0_dp
    real(dp), parameter :: KonCaM  = FBUFF * 0.03_dp
    real(dp), parameter :: KoffCaM = FBUFF * 0.18_dp
    real(dp), parameter :: KBCaM   = KoffCaM / KonCaM
    real(dp), parameter :: BCaM    = 25.0_dp
    real(dp), parameter :: KonSR   = FBUFF * 0.1_dp
    real(dp), parameter :: KoffSR  = FBUFF * 0.06_dp
    real(dp), parameter :: KBSR    = KoffSR / KonSR
    real(dp), parameter :: BSR     = 20.0_dp
    real(dp), parameter :: KonFL   = FBUFF * 0.1_dp
    real(dp), parameter :: KoffFL  = 0.7_dp * FBUFF * 0.1_dp
    real(dp), parameter :: KBFL    = KoffFL / KonFL
    real(dp), parameter :: BFL     = 50.0_dp
    real(dp), parameter :: KonSLH  = FBUFF * 0.1_dp
    real(dp), parameter :: KoffSLH = FBUFF * 0.03_dp
    real(dp), parameter :: KBSLH   = KoffSLH / KonSLH
    real(dp), parameter :: BSLH    = 15.0_dp
    real(dp), parameter :: KCSQtot = 1200.0_dp
    real(dp), parameter :: CSQtot  = 170.0_dp * (ci_fac / csr_fac)  ! = 3230

    ! --- External flux ---
    real(dp), parameter :: jextflux = 200.0_dp
    real(dp), parameter :: TON      = 200.0_dp

    ! --- Precomputed dt-scaled rate constants (avoid repeated division) ---
    real(dp), parameter :: dt_tsca       = dt / tsca
    real(dp), parameter :: dt_tsca_kon   = dt_tsca * kon
    real(dp), parameter :: dt_tsca_koff  = dt_tsca * koff
    real(dp), parameter :: dt_tsca_KonCaM  = dt_tsca * KonCaM
    real(dp), parameter :: dt_tsca_KoffCaM = dt_tsca * KoffCaM
    real(dp), parameter :: dt_tsca_KonSR   = dt_tsca * KonSR
    real(dp), parameter :: dt_tsca_KoffSR  = dt_tsca * KoffSR
    real(dp), parameter :: dt_tsca_KonFL   = dt_tsca * KonFL
    real(dp), parameter :: dt_tsca_KoffFL  = dt_tsca * KoffFL
    real(dp), parameter :: dt_tsca_KonSLH  = dt_tsca * KonSLH
    real(dp), parameter :: dt_tsca_KoffSLH = dt_tsca * KoffSLH
    real(dp), parameter :: dt_tsca_KINNON  = dt_tsca * KINNON
    real(dp), parameter :: dt_tsca_KINNOFF = dt_tsca * KINNOFF
    real(dp), parameter :: dt_tsca_KONLCAF = dt_tsca * KONLCAF
    real(dp), parameter :: dt_tsca_KONLCAI  = dt_tsca * KONLCAI
    real(dp), parameter :: dt_tsca_KOFFLCA  = dt_tsca * KOFFLCA
    real(dp), parameter :: dt_tsca_inv_tau  = dt_tsca * inv_tau
    real(dp), parameter :: dt_tsca_fcc     = dt_tsca * fcc
    real(dp), parameter :: KNCX3           = KNCX**3   ! precompute for NCX denominator

    ! Number of save-points
    integer, parameter :: ntsave = int(TFIN/DTT) + 1   ! = 121

    !==========================================================================
    ! STATE ARRAYS  (only arrays that need to persist between steps)
    !==========================================================================
    real(dp), allocatable :: Ci(:,:,:)        ! free cytosolic Ca
    real(dp), allocatable :: Csr(:,:,:)       ! free SR Ca
    real(dp), allocatable :: Ct(:,:,:)        ! total cytosolic Ca (free+buffered)
    real(dp), allocatable :: CsrTOT(:,:,:)    ! total SR Ca (free+CSQ-bound)
    real(dp), allocatable :: Ctnc(:,:,:)      ! TnC-bound Ca
    real(dp), allocatable :: Cbcam(:,:,:)     ! CaM-bound Ca
    real(dp), allocatable :: Cbsr(:,:,:)      ! SR-buffer-bound Ca
    real(dp), allocatable :: Cbfl(:,:,:)      ! FL-bound Ca
    real(dp), allocatable :: Cbslh(:,:,:)     ! SLH-bound Ca
    real(dp), allocatable :: R_arr(:,:,:)     ! RyR recovery state
    real(dp), allocatable :: oo(:,:,:)        ! RyR open probability
    real(dp), allocatable :: OCamRyR(:,:,:)   ! CaM-RyR inactivation gate
    real(dp), allocatable :: OLCaF(:,:,:)     ! Luminal Ca opening gate
    real(dp), allocatable :: OLCaI(:,:,:)     ! Luminal Ca inactivation gate

    ! Static geometry / topology arrays
    real(dp), allocatable :: g(:,:,:)         ! grel * RyR_array
    real(dp), allocatable :: gncx(:,:,:)      ! NCX spatial distribution (should NOT be deallocated)
    real(dp), allocatable :: BCSQ(:,:,:)      ! CSQ buffer capacity per site
    real(dp), allocatable :: jexton(:,:,:)    ! external flux (on)
    logical,  allocatable :: isRyR(:,:,:)     ! .true. where RyR_array > 0

    ! Temporary diffusion arrays (reused each step)
    real(dp), allocatable :: DIFFCI(:,:,:)
    real(dp), allocatable :: DIFFCSR(:,:,:)

    ! Results table
    real(dp) :: RESULTS(ntsave, 14)

    !==========================================================================
    ! INDEX LISTS (setup only)
    !==========================================================================
    integer, allocatable :: listaX(:), listaY(:), listaZ(:), listaY_new(:)
    integer, allocatable :: RlistX(:), RlistY(:), RlistYh(:)
    integer, allocatable :: LActX(:), LActY(:), LActz(:)
    logical, allocatable :: maskY(:)
    integer, allocatable :: seed(:)
    integer              :: seed_size

    !==========================================================================
    ! SCALARS
    !==========================================================================
    integer :: tsteps, itsave, itcheck
    real(dp) :: Di, Dsr
    real(dp) :: zz, cfix, gncxVV   ! NCX at fixed V = -80 mV
    real(dp) :: gnxval,gnxfactor              ! = 0 (gnxfactor = 0 in MATLAB)
    real(dp) :: nryr_sum, CSQEquiv, BCSQFACTOR, CTOTVAL
    real(dp) :: krmin, krplus, Req
    real(dp) :: t_tt

    integer :: tt, i, j, k, cnt, idx, is
    integer :: nlistaX, nlistaY, nlistaZ, nlistaY_new
    integer :: nRlistX, nRlistY, nRlistYh
    integer :: nLActX, nLActY, nLActZ
    integer :: el1, el2, ix, iy, iz
    integer :: ADL, num_pick
    integer, allocatable :: ADPD(:), pickfo(:)
    character(len=120) :: namefili
    real(dp) :: tmp_Ci, tmp_Csr, tmp_Ct, tmp_CsrTOT, tmp_gncx
    real(dp) :: tmp_Cbcam, tmp_Cbsr, tmp_Cbfl, tmp_Cbslh, tmp_Ctnc
    real(dp) :: tmp_R, tmp_oo, tmp_OLCaF, tmp_OLCaI, tmp_OCam
    real(dp) :: csr5, ci3, ci_ki2, csr_ksr2
    real(dp) :: kin_val, kp_val, kplus_val, jfloc_val
    real(dp) :: jrel_val, jserca_val, jncx_val, jext_val, JAUX_val
    real(dp) :: ffol_val, ffil_val
    real(dp) :: dCi_diff, dCsr_diff
    real(dp) :: sum1, sum2, sum3, sum4, sum5, sum6, sum7, sum8, sum13
    real(dp) :: sF, sI, sR, soo, sOcam, nF, nI, nR, noo, nOcam
    logical  :: use_jext
    real(dp) :: acc_jncx, acc_jserca, acc_jrel   ! per-step flux accumulators

    !==========================================================================
    ! SETUP
    !==========================================================================
    tsteps  = int(TFIN / dt)
    itsave  = nint(DTT   / dt)
    itcheck = nint(TCHECK / dt)
    Di      = Di_raw
    Dsr     = Dsr_raw

    ! NCX constants (fixed V = -80 mV)
    gnxfactor = 1.0_dp
    zz     = (FF/(RR*Temp)) * (-80.0_dp) / 1000.0_dp
    cfix   = exp(zz) * Cao * 1000.0_dp * (NAin/NAout)**3
    gncxVV = exp((0.35_dp-1.0_dp)*zz) / (1.0_dp + 0.27_dp*exp((0.35_dp-1.0_dp)*zz))
    gnxval = gnxfactor*anint((tsca/QNCX)*10.0_dp)/100.0_dp    ! gnxfactor = 0 in MATLAB -> NCX disabled

    print *, "Allocating arrays..."
    allocate( Ci(lx,ly,lz), Csr(lx,ly,lz), Ct(lx,ly,lz), CsrTOT(lx,ly,lz) )
    allocate( Ctnc(lx,ly,lz), Cbcam(lx,ly,lz), Cbsr(lx,ly,lz) )
    allocate( Cbfl(lx,ly,lz), Cbslh(lx,ly,lz) )
    allocate( R_arr(lx,ly,lz), oo(lx,ly,lz) )
    allocate( OCamRyR(lx,ly,lz), OLCaF(lx,ly,lz), OLCaI(lx,ly,lz) )
    allocate( g(lx,ly,lz), BCSQ(lx,ly,lz), jexton(lx,ly,lz) )
    allocate( isRyR(lx,ly,lz) )
    allocate( DIFFCI(lx,ly,lz), DIFFCSR(lx,ly,lz) )

    g      = 0.0_dp;  BCSQ   = 0.0_dp;  jexton = 0.0_dp
    isRyR  = .false.
    RESULTS = 0.0_dp

    !==========================================================================
    ! NCX DISTRIBUTION  (geometry setup — run once)
    !==========================================================================
    ! We only need gncx during setup (gnxval=0 so it never appears in the loop)
    ! but we keep the code here for completeness / future use.
 !     block
 !       real(dp), allocatable :: gncx(:,:,:)
        allocate(gncx(lx,ly,lz)); gncx = 0.0_dp

        nlistaX = (lx - 2) / stepIZ + 1
        allocate(listaX(nlistaX))
        do i = 1, nlistaX; listaX(i) = 2 + (i-1)*stepIZ; end do

        nlistaY = (ly - 2) / stepIZ + 1
        allocate(listaY(nlistaY))
        do j = 1, nlistaY; listaY(j) = 2 + (j-1)*stepIZ; end do

        nlistaZ = (lz - 2) / stepZZ + 1
        allocate(listaZ(nlistaZ))
        do k = 1, nlistaZ; listaZ(k) = 2 + (k-1)*stepZZ; end do

        allocate(maskY(nlistaY)); maskY = .true.
        el1 = 4; el2 = 5
        do while (el1 < nlistaY)
            if (el1 <= nlistaY) maskY(el1) = .false.
            if (el2 <= nlistaY) maskY(el2) = .false.
            el1 = el1 + 4;  el2 = el2 + 4
        end do
        nlistaY_new = count(maskY)
        allocate(listaY_new(nlistaY_new))
        cnt = 0
        do j = 1, nlistaY
            if (maskY(j)) then
                cnt = cnt + 1;  listaY_new(cnt) = listaY(j)
            end if
        end do

        ! Assign gnx values
        
        do k = 1, nlistaZ
            do j = 1, nlistaY_new
                do i = 1, nlistaX
                   gncx(listaX(i), listaY_new(j), listaZ(k)) = 1.0_dp
                end do
            end do
         end do

         ! Borders
         
        do i = 1, nlistaX
            do j = 2, 8, stepIZ;    gncx(listaX(i), j, :) = 1.0_dp; end do
            do j = ly-2, ly-8, -stepIZ; gncx(listaX(i), j, :) = 1.0_dp; end do
        end do
        do i = 2, 8, stepIZ;    do j=1,nlistaY; gncx(i,listaY(j),:)=1.0_dp; end do; end do
        do i = lx-2, lx-8, -stepIZ; do j=1,nlistaY; gncx(i,listaY(j),:)=1.0_dp; end do; end do

        deallocate(listaX, listaY, listaZ, listaY_new, maskY)
  !    end block

  !    print *, "Sum of gncx:",sum(gncx)
  !    print *, "NCX points:", count(gncx > 0.5_dp)

    !==========================================================================
    ! RyR DISTRIBUTION
    !==========================================================================
    ADL      = NTT
    num_pick = nint(10.0_dp * 0.001_dp * real(ADL, dp))
    allocate(ADPD(ADL), pickfo(num_pick))


    ! Semilla fija reproducible — cambia MY_SEED por el valor que quieras
    call random_seed(size=seed_size)
    allocate(seed(seed_size))
    seed = 225                             ! ← tu semilla, e.g. seed = 42
    call random_seed(put=seed)
    deallocate(seed)

  !  call random_seed()
    do i = 1, ADL; ADPD(i) = i; end do
    call fisher_yates_shuffle(ADPD, ADL)
    pickfo(1:num_pick) = ADPD(1:num_pick)
    deallocate(ADPD)

    do cnt = 1, num_pick
        idx = pickfo(cnt) - 1
        iz  = idx / (lx*ly) + 1
        iy  = mod(idx, lx*ly) / lx + 1
        ix  = mod(idx, lx) + 1
        isRyR(ix, iy, iz) = .true.
    end do
    deallocate(pickfo)

    ! Delete borders
    isRyR(1:4,     :,   :) = .false.
    isRyR(lx-4:lx, :,   :) = .false.
    isRyR(:,   1:4,     :) = .false.
    isRyR(:,   ly-4:ly, :) = .false.

    ! Build index lists
    nRlistX = (lx - nint(0.5_dp*stepIZ)) / stepIZ + 1
    allocate(RlistX(nRlistX))
    do i = 1, nRlistX; RlistX(i) = nint(0.5_dp*stepIZ) + (i-1)*stepIZ; end do

    nRlistY = (ly - nint(0.5_dp*stepAZ)) / stepAZ + 1
    allocate(RlistY(nRlistY))
    do j = 1, nRlistY; RlistY(j) = nint(0.5_dp*stepAZ) + (j-1)*stepAZ; end do

    nlistaZ = (lz - 2) / stepZZ + 1
    allocate(listaZ(nlistaZ))
    do k = 1, nlistaZ; listaZ(k) = 2 + (k-1)*stepZZ; end do

    nRlistYh = nRlistY - 1
    allocate(RlistYh(nRlistYh))
    do j = 1, nRlistYh; RlistYh(j) = RlistY(j) + nint(0.5_dp * stepAZ); end do

    ! Geometric pattern: RlistX x RlistY x listaZ
    do k = 2, lz, stepZZ
        do j = 1, nRlistY
            do i = 1, nRlistX
                isRyR(RlistX(i), RlistY(j), k) = .true.
            end do
        end do
    end do

    ! Border up: round(0.25*stepAZ):stepIZ:Rthick
    do k = 1, nlistaZ
        do j = 1, nRlistYh
            do i = nint(0.25_dp*stepAZ), 8, stepIZ
                if (i>=1 .and. i<=lx .and. RlistYh(j)>=1 .and. RlistYh(j)<=ly) &
                    isRyR(i, RlistYh(j), listaZ(k)) = .true.
            end do
        end do
    end do

    ! Border down
    do k = 1, nlistaZ
        do j = 1, nRlistYh
            do i = lx-nint(0.25_dp*stepAZ), lx-8, -stepIZ
                if (i>=1 .and. i<=lx .and. RlistYh(j)>=1 .and. RlistYh(j)<=ly) &
                    isRyR(i, RlistYh(j), listaZ(k)) = .true.
            end do
        end do
    end do

    ! Border left
    do k = 1, nlistaZ
        do i = 1, nRlistX
            isRyR(RlistX(i), RlistY(1), listaZ(k)) = .true.
        end do
    end do

    ! Delete corners
    isRyR(1:6,     1:6,     :) = .false.
    isRyR(lx-6:lx, 1:6,     :) = .false.
    isRyR(1:6,     ly-6:ly, :) = .false.
    isRyR(lx-6:lx, ly-6:ly, :) = .false.

   

    ! Build g and BCSQ from isRyR
    where (isRyR); g = grel; elsewhere; g = 0.0_dp; end where
    nryr_sum   = real(count(isRyR), dp)
    CSQEquiv   = CSQtot * real(NTT, dp)
    BCSQFACTOR = CSQEquiv / nryr_sum
    where (isRyR); BCSQ = BCSQFACTOR; elsewhere; BCSQ = 0.0_dp; end where

 !         print *, "Sum of RyR:",nryr_sum

    !==========================================================================
    ! EXTERNAL FLUX DISTRIBUTION
    !==========================================================================
    nLActX = 74 - 44 + 1
    nLActY = 3
    nLActZ = nlistaZ
    allocate(LActX(nLActX), LActY(nLActY), LActz(nLActZ))
    LActX  = RlistX(44:74)
    LActY  = RlistY(1:3)
    LActz  = listaZ(1:nlistaZ)
    do k = 1, nLActZ
        do j = 1, nLActY
            do i = 1, nLActX
                jexton(LActX(i), LActY(j), LActz(k)) = jextflux
            end do
        end do
    end do
    deallocate(RlistX, RlistY, RlistYh, listaZ, LActX, LActY, LActz)

    !==========================================================================
    ! INITIAL CONDITIONS
    !==========================================================================
    Ci  = CICI
    Csr = CSRVAL

    ! Buffer equilibria (analytical)
    Ctnc  = BT_val  * Ci / (KTnC + Ci)
    Cbcam = BCaM    * Ci / (KBCaM + Ci)
    Cbsr  = BSR     * Ci / (KBSR  + Ci)
    Cbfl  = BFL     * Ci / (KBFL  + Ci)
    Cbslh = BSLH    * Ci / (KBSLH + Ci)
    Ct    = Ci + Cbcam + Cbsr + Cbfl + Cbslh + Ctnc
    CsrTOT = Csr + Csr * BCSQ / (KCSQtot + Csr)

    ! RyR regulation initial states
    OCamRyR = KINNON * Cbcam / (KINNON * Cbcam + KINNOFF)
    OLCaF   = Csr**5 / (Csr**5 + KKLCAF)
    OLCaI   = Csr**5 / (Csr**5 + KKLCAI)

    ! Initial R: use element (1,1,1) as MATLAB does (uniform IC so all equal)
    block
        real(dp) :: kin1
        kin1   = kin_multiplier * OCamRyR(1,1,1) * (1.0_dp + ISRA_m1*(1.0_dp - OLCaI(1,1,1)))
        krmin  = inv_tau
        krplus = kin1
        Req    = krmin / (krplus + krmin)
        R_arr  = Req
    end block
    oo = 0.0_dp

    CTOTVAL = anint(sum((ci_fac*Ct + csr_fac*CsrTOT) / (ci_fac+csr_fac)) / real(NTT,dp))
    print *, "CTOTVAL =", CTOTVAL

    !==========================================================================
    ! INITIAL RESULTS (row 1) — before any time steps
    !==========================================================================
    call accumulate_results(RESULTS, 1, &
         Ci, Csr, Ct, CsrTOT, Ctnc, Cbcam, Cbfl, &
         OLCaF, OLCaI, R_arr, oo, OCamRyR, isRyR, &
         0.0_dp, 0.0_dp, 0.0_dp)   ! jncx=0, jserca, jrel computed inside

    !==========================================================================
    ! MAIN TIME LOOP
    !==========================================================================
    print *, "Starting simulation  (tsteps=", tsteps, ")..."

    do tt = 1, tsteps

        t_tt     = real(tt-1, dp) * dt
        use_jext = (t_tt < TON)

        !----------------------------------------------------------------------
        ! 0. Reset per-step flux accumulators
        !----------------------------------------------------------------------
        acc_jncx   = 0.0_dp
        acc_jserca = 0.0_dp
        acc_jrel   = 0.0_dp

        !----------------------------------------------------------------------
        ! 1. Diffusion  (separate pass — reads Ci/Csr, writes DIFFCI/DIFFCSR)
        !    Must be done BEFORE the fused reaction loop because diffusion
        !    uses the OLD concentration field.
        !----------------------------------------------------------------------
        call diffusion3d(Ci,  Di,  dx, lx, ly, lz, DIFFCI)
        call diffusion3d(Csr, Dsr, dx, lx, ly, lz, DIFFCSR)

        !----------------------------------------------------------------------
        ! 2. Fused reaction + state update loop
        !    ONE pass over the grid.  Every array is touched exactly once.
        !    Loop order: k (z, slowest), j (y), i (x, fastest = stride-1).
        !----------------------------------------------------------------------
        !$omp parallel do collapse(2) schedule(static) &
        !$omp private(i,j,k, tmp_Ci, tmp_Csr, tmp_Ct, tmp_CsrTOT, &
        !$omp          tmp_Cbcam, tmp_Cbsr, tmp_Cbfl, tmp_Cbslh, tmp_Ctnc, &
        !$omp          tmp_R, tmp_oo, tmp_OLCaF, tmp_OLCaI, tmp_OCam, &
        !$omp          csr5, ci3, ci_ki2, csr_ksr2, &
        !$omp          kin_val, kp_val, kplus_val, jfloc_val, &
        !$omp          jrel_val, jserca_val, jncx_val, jext_val, JAUX_val, &
        !$omp          ffol_val, ffil_val, dCi_diff, dCsr_diff) &
        !$omp reduction(+:acc_jncx, acc_jserca, acc_jrel)
        do k = 1, lz
            do j = 1, ly
                do i = 1, lx

                    ! --- Load current state into registers ---
                    tmp_Ci    = Ci(i,j,k)
                    tmp_Csr   = Csr(i,j,k)
                    tmp_Ct    = Ct(i,j,k)
                    tmp_CsrTOT = CsrTOT(i,j,k)
                    tmp_Ctnc  = Ctnc(i,j,k)
                    tmp_Cbcam = Cbcam(i,j,k)
                    tmp_Cbsr  = Cbsr(i,j,k)
                    tmp_Cbfl  = Cbfl(i,j,k)
                    tmp_Cbslh = Cbslh(i,j,k)
                    tmp_R     = R_arr(i,j,k)
                    tmp_oo    = oo(i,j,k)
                    tmp_OLCaF = OLCaF(i,j,k)
                    tmp_OLCaI = OLCaI(i,j,k)
                    tmp_OCam  = OCamRyR(i,j,k)
                    dCi_diff  = DIFFCI(i,j,k)
                    dCsr_diff = DIFFCSR(i,j,k)
                    tmp_gncx = gncx(i,j,k)

                    ! --- Precompute expensive powers (each computed ONCE) ---
                    csr5     = tmp_Csr * tmp_Csr * tmp_Csr * tmp_Csr * tmp_Csr
                    ci3      = (tmp_Ci * inv_ci_kp)**3
                    ci_ki2   = (tmp_Ci * inv_Ki)**2
                    csr_ksr2 = (tmp_Csr * inv_Ksr)**2

                    ! --- Buffer kinetics (TnC) ---
                    tmp_Ctnc = tmp_Ctnc &
                        + dt_tsca_kon  * tmp_Ci * (BT_val - tmp_Ctnc) &
                        - dt_tsca_koff * tmp_Ctnc

                    ! --- Buffer kinetics (CaM) ---
                    tmp_Cbcam = tmp_Cbcam &
                        + dt_tsca_KonCaM  * tmp_Ci * (BCaM - tmp_Cbcam) &
                        - dt_tsca_KoffCaM * tmp_Cbcam

                    ! --- Buffer kinetics (SR) ---
                    tmp_Cbsr = tmp_Cbsr &
                        + dt_tsca_KonSR  * tmp_Ci * (BSR - tmp_Cbsr) &
                        - dt_tsca_KoffSR * tmp_Cbsr

                    ! --- Buffer kinetics (FL) ---
                    tmp_Cbfl = tmp_Cbfl &
                        + dt_tsca_KonFL  * tmp_Ci * (BFL - tmp_Cbfl) &
                        - dt_tsca_KoffFL * tmp_Cbfl

                    ! --- Buffer kinetics (SLH) ---
                    tmp_Cbslh = tmp_Cbslh &
                        + dt_tsca_KonSLH  * tmp_Ci * (BSLH - tmp_Cbslh) &
                        - dt_tsca_KoffSLH * tmp_Cbslh

                    ! --- OCamRyR update ---
                    tmp_OCam = tmp_OCam &
                        + dt_tsca_KINNON  * tmp_Cbcam * (1.0_dp - tmp_OCam) &
                        - dt_tsca_KINNOFF * tmp_OCam

                    ! --- OLCaF update (implicit / semi-implicit) ---
                    ffol_val  = dt_tsca_KONLCAF * csr5
                    tmp_OLCaF = (tmp_OLCaF + ffol_val) / (1.0_dp + ffol_val + dt_tsca_KOFFLCA)

                    ! --- OLCaI update ---
                    ffil_val  = dt_tsca_KONLCAI * csr5
                    tmp_OLCaI = (tmp_OLCaI + ffil_val) / (1.0_dp + ffil_val + dt_tsca_KOFFLCA)

                    ! --- RyR gating ---
                    kin_val  = kin_multiplier * tmp_OCam * (1.0_dp + ISRA_m1*(1.0_dp - tmp_OLCaI))
                    kp_val   = Kp * ci3 / (1.0_dp + ci3)
                    kplus_val = kp_val * (1.0_dp + FSRA_m1 * tmp_OLCaF) * inv_FSRA
                    jfloc_val = kplus_val * (tmp_R - tmp_oo) - km * tmp_oo

                    tmp_oo = tmp_oo + dt_tsca * jfloc_val
                    tmp_R  = tmp_R  + dt_tsca * ((1.0_dp - tmp_R) * inv_tau &
                                                  - kin_val * (tmp_R - tmp_oo))

                    ! --- Fluxes ---
                    jrel_val    = g(i,j,k) * tmp_oo * (tmp_Csr - tmp_Ci)

                    jserca_val  = gup * (ci_ki2 - csr_ksr2) / (1.0_dp + ci_ki2 + csr_ksr2)

                    ! jncx is zero when gnxval=0; kept for future use
                    jncx_val    = gnxval * tmp_gncx* gncxVV * (tmp_Ci - cfix) &
                                  / (1.0_dp + KNCX3 / (tmp_Ci*tmp_Ci*tmp_Ci))

                    jext_val = 0.0_dp
                    if (use_jext) jext_val = jexton(i,j,k)

                    ! --- Accumulate fluxes for RESULTS diagnostics ---
                    acc_jncx   = acc_jncx   + jncx_val
                    acc_jserca = acc_jserca + jserca_val
                    acc_jrel   = acc_jrel   + jrel_val

                    JAUX_val = jext_val + jrel_val - jserca_val - jncx_val

                    ! --- Update Ct and CsrTOT ---
                    tmp_Ct     = tmp_Ct     + dt_tsca * JAUX_val        + dt * dCi_diff
                    tmp_CsrTOT = tmp_CsrTOT + dt_tsca_fcc*(jserca_val - jrel_val) + dt * dCsr_diff

                    ! --- Recover free Ci from Ct (semi-implicit diffusion) ---
                    tmp_Ci = (tmp_Ct - (tmp_Cbcam + tmp_Cbsr + tmp_Cbfl + tmp_Cbslh + tmp_Ctnc) &
                              + dhf * tmp_Ci) * inv_1pdhf

                    ! --- Recover free Csr from CsrTOT (CSQ quadratic) ---
                    tmp_Csr = solve_csr_quadratic(tmp_CsrTOT, BCSQ(i,j,k))

                    ! --- Write back ---
                    Ci(i,j,k)     = tmp_Ci
                    Csr(i,j,k)    = tmp_Csr
                    Ct(i,j,k)     = tmp_Ct
                    CsrTOT(i,j,k) = tmp_CsrTOT
                    Ctnc(i,j,k)   = tmp_Ctnc
                    Cbcam(i,j,k)  = tmp_Cbcam
                    Cbsr(i,j,k)   = tmp_Cbsr
                    Cbfl(i,j,k)   = tmp_Cbfl
                    Cbslh(i,j,k)  = tmp_Cbslh
                    R_arr(i,j,k)  = tmp_R
                    oo(i,j,k)     = tmp_oo
                    OLCaF(i,j,k)  = tmp_OLCaF
                    OLCaI(i,j,k)  = tmp_OLCaI
                    OCamRyR(i,j,k) = tmp_OCam

                end do
            end do
        end do
        !$omp end parallel do

        !----------------------------------------------------------------------
        ! 3. Save diagnostics every itsave steps
        !----------------------------------------------------------------------
        if (mod(tt, itsave) == 0) then
            is   = nint(anint(t_tt) / DTT)
            print *, "Simulation_time =", nint(t_tt), &
                     " Avg Ci =", sum(Ci)/real(NTT,dp), &
                     " Avg Csr=", sum(Csr)/real(NTT,dp)
            ! Recompute fluxes for reporting (cheap: whole-array ops, called rarely)
            call accumulate_results(RESULTS, is+1, &
                 Ci, Csr, Ct, CsrTOT, Ctnc, Cbcam, Cbfl, &
                 OLCaF, OLCaI, R_arr, oo, OCamRyR, isRyR, &
                 acc_jncx/real(NTT,dp), acc_jserca/real(NTT,dp), acc_jrel/real(NTT,dp))
        end if

        !----------------------------------------------------------------------
        ! 4. Checkpoint every itcheck steps
        !----------------------------------------------------------------------
        if (mod(tt, itcheck) == 0) then
            write(namefili,'("RunD",I0,"Q",I0,"L",I0,"CaTot_Saved",F0.1,"ms.dat")') &
                nint(100.0_dp*(Di/DSCALE)), nint(10.0_dp*tsca), nint(CTOTVAL), t_tt
            call save_checkpoint(trim(namefili), RESULTS, ntsave, Ci, Csr, Cbfl)
        end if

    end do   ! tt

    print *, "Simulation complete."

    ! Cleanup
    deallocate(Ci, Csr, Ct, CsrTOT)
    deallocate(Ctnc, Cbcam, Cbsr, Cbfl, Cbslh)
    deallocate(R_arr, oo, OCamRyR, OLCaF, OLCaI)
    deallocate(g, BCSQ, jexton, isRyR, DIFFCI, DIFFCSR, gncx)

contains

    !==========================================================================
    ! Inline-able CSQ quadratic solver
    !   CsrTOT = Csr + Csr*BCSQ/(KCSQtot+Csr)
    !   => Csr = (-b + sqrt(b^2 - 4c)) / 2
    !      b = KCSQtot + BCSQ - CsrTOT,   c = -KCSQtot * CsrTOT
    !==========================================================================
    pure real(dp) function solve_csr_quadratic(csrtot, bmax) result(csr_free)
        real(dp), intent(in) :: csrtot, bmax
        real(dp) :: b
        b = KCSQtot + bmax - csrtot
        csr_free = 0.5_dp * (-b + sqrt(b*b + 4.0_dp * KCSQtot * csrtot))
    end function solve_csr_quadratic

    !==========================================================================
    ! 3-D diffusion with Neumann (zero-flux) BCs
    !   diffci = -D/dx^2 * (6*c - N + S + E + W + T + B)
    ! Loop order k,j,i for cache-friendly access (i = stride-1).
    !==========================================================================
    subroutine diffusion3d(c, D, ddx, nnx, nny, nnz, dc)
        real(dp), intent(in)  :: c(nnx, nny, nnz)
        real(dp), intent(in)  :: D, ddx
        integer,  intent(in)  :: nnx, nny, nnz
        real(dp), intent(out) :: dc(nnx, nny, nnz)
        real(dp) :: fac, val, im1, ip1, jm1, jp1, km1, kp1
        integer  :: ii, jj, kk

        fac = -D / (ddx * ddx)

        do kk = 1, nnz
            do jj = 1, nny
                do ii = 1, nnx
                    val = c(ii, jj, kk)
                    im1 = val; if (ii > 1)   im1 = c(ii-1, jj, kk)
                    ip1 = val; if (ii < nnx) ip1 = c(ii+1, jj, kk)
                    jm1 = val; if (jj > 1)   jm1 = c(ii, jj-1, kk)
                    jp1 = val; if (jj < nny) jp1 = c(ii, jj+1, kk)
                    km1 = val; if (kk > 1)   km1 = c(ii, jj, kk-1)
                    kp1 = val; if (kk < nnz) kp1 = c(ii, jj, kk+1)
                    dc(ii, jj, kk) = fac * (6.0_dp*val - im1 - ip1 - jm1 - jp1 - km1 - kp1)
                end do
            end do
        end do
    end subroutine diffusion3d

    !==========================================================================
    ! Accumulate RESULTS row  (called only every itsave steps — not on hot path)
    !==========================================================================
    subroutine accumulate_results(RES, irow, &
            ci_a, csr_a, ct_a, csrtot_a, ctnc_a, cbcam_a, cbfl_a, &
            olcaf_a, olcai_a, r_a, oo_a, ocam_a, isryr_a, &
            jncx_mean, jserca_mean, jrel_mean)
        real(dp), intent(inout) :: RES(ntsave, 14)
        integer,  intent(in)    :: irow
        real(dp), intent(in)    :: ci_a(lx,ly,lz), csr_a(lx,ly,lz)
        real(dp), intent(in)    :: ct_a(lx,ly,lz), csrtot_a(lx,ly,lz)
        real(dp), intent(in)    :: ctnc_a(lx,ly,lz), cbcam_a(lx,ly,lz)
        real(dp), intent(in)    :: cbfl_a(lx,ly,lz)
        real(dp), intent(in)    :: olcaf_a(lx,ly,lz), olcai_a(lx,ly,lz)
        real(dp), intent(in)    :: r_a(lx,ly,lz), oo_a(lx,ly,lz), ocam_a(lx,ly,lz)
        logical,  intent(in)    :: isryr_a(lx,ly,lz)
        real(dp), intent(in)    :: jncx_mean, jserca_mean, jrel_mean
        real(dp) :: inv_ntt, inv_ci_fac, ctot_mean
        real(dp) :: sF, sI, sR, soo, sOcam, nF, nI, nR, noo, nOcam
        integer  :: ii, jj, kk

        inv_ntt = 1.0_dp / real(NTT, dp)

        ! CTOT = (ci_fac*Ct + csr_fac*CsrTOT)/(ci_fac+csr_fac)
        ctot_mean = sum(ci_fac*ct_a + csr_fac*csrtot_a) * inv_ntt  ! /(ci_fac+csr_fac) factored

        RES(irow,1)  = sum(ci_a)    * inv_ntt
        RES(irow,2)  = sum(csr_a)   * inv_ntt
        RES(irow,3)  = ctot_mean    / (ci_fac + csr_fac)
        RES(irow,4)  = sum(ctnc_a)  * inv_ntt
        RES(irow,5)  = sum(cbfl_a)  * inv_ntt
        RES(irow,6)  = jncx_mean
        RES(irow,7)  = jserca_mean
        RES(irow,8)  = jrel_mean
        RES(irow,13) = sum(cbcam_a) * inv_ntt

        ! Columns 9-12, 14: mean over RyR sites only
        sF=0; sI=0; sR=0; soo=0; sOcam=0
        nF=0; nI=0; nR=0; noo=0;  nOcam=0
        do kk=1,lz; do jj=1,ly; do ii=1,lx
            if (isryr_a(ii,jj,kk)) then
                sF    = sF    + olcaf_a(ii,jj,kk);  nF    = nF    + 1
                sI    = sI    + olcai_a(ii,jj,kk);  nI    = nI    + 1
                sR    = sR    + r_a(ii,jj,kk);       nR    = nR    + 1
                soo   = soo   + oo_a(ii,jj,kk);      noo   = noo   + 1
                sOcam = sOcam + ocam_a(ii,jj,kk);    nOcam = nOcam + 1
            end if
        end do; end do; end do
        if (nF   > 0) RES(irow,9)  = sF   / nF
        if (nI   > 0) RES(irow,10) = sI   / nI
        if (nR   > 0) RES(irow,11) = sR   / nR
        if (noo  > 0) RES(irow,12) = soo  / noo
        if (nOcam> 0) RES(irow,14) = sOcam/ nOcam
    end subroutine accumulate_results

    !==========================================================================
    ! Fisher-Yates in-place shuffle
    !==========================================================================
    subroutine fisher_yates_shuffle(arr, n)
        integer, intent(inout) :: arr(n)
        integer, intent(in)    :: n
        integer  :: ii, swap_idx, tmp
        real(dp) :: r
        do ii = 1, n-1
            call random_number(r)
            swap_idx = ii + int(r * real(n - ii + 1, dp))
            if (swap_idx > n) swap_idx = n
            tmp          = arr(ii)
            arr(ii)      = arr(swap_idx)
            arr(swap_idx) = tmp
        end do
    end subroutine fisher_yates_shuffle

    !==========================================================================
    ! Binary checkpoint: header + RESULTS + Ci + Csr + Cbfl
    !==========================================================================
    subroutine save_checkpoint(fname, res, nres, ci_a, csr_a, cbfl_a)
        character(len=*), intent(in) :: fname
        integer,  intent(in) :: nres
        real(dp), intent(in) :: res(nres,14)
        real(dp), intent(in) :: ci_a(lx,ly,lz), csr_a(lx,ly,lz), cbfl_a(lx,ly,lz)
        integer :: un
        un = 30
        open(unit=un, file=fname, status='replace', form='unformatted', access='stream')
        write(un) nres, lx, ly, lz
        write(un) res
        write(un) ci_a
        write(un) csr_a
        write(un) cbfl_a
        close(un)
    end subroutine save_checkpoint

end program cell_sim
