using JDQMCMeasurements
using Test
using LinearAlgebra
using LatticeUtilities
using Statistics

@testset "JDQMCMeasurements.jl" begin
    
    # fermi function
    function fermi(ϵ, β)

        return (1-tanh(β/2*ϵ))/2
    end

    # calculate exact analytic value for the retarded imaginary Green's function
    function retarded_greens(τ,β,ϵ,U)
        
        gτ = similar(ϵ)
        @. gτ = inv(exp(τ*ϵ) + exp((τ-β)*ϵ))
        Gτ = U * Diagonal(gτ) * adjoint(U)
        logdetGτ, sgndetGτ = logabsdet(Diagonal(gτ))
        
        return Gτ, logdetGτ, sgndetGτ
    end

    # calculate exact analytic value for the advanced imaginary Green's function
    function advanced_greens(τ,β,ϵ,U)
        
        gτ = similar(ϵ)
        @. gτ = -inv(exp(-τ*ϵ) + exp(-(τ-β)*ϵ))
        Gτ = U * Diagonal(gτ) * adjoint(U)
        logdetGτ, sgndetGτ = logabsdet(Diagonal(gτ))
        
        return Gτ, logdetGτ, sgndetGτ
    end

    # model parameters
    t = 1.0 # hopping amplitude
    μ = 0.0 # chemical potential
    L = 3 # lattice size
    β = 3.5 # inverse temperature
    Δτ = 0.1 # discretization in imaginary time

    # calculate length of imagninary time axis
    Lτ = round(Int, β/Δτ)

    # construct neighbor table for honeycomb lattice
    unit_cell = UnitCell(lattice_vecs = [[3/2,√3/2],[3/2,-√3/2]],
                         basis_vecs = [[0.,0.],[1.,0.]])
    lattice = Lattice(L = [L,L], periodic = [true,true])
    bond_1 = Bond((1,2), [0,0])
    bond_2 = Bond((1,2), [-1,0])
    bond_3 = Bond((1,2), [0,-1])
    neighbor_table = build_neighbor_table([bond_1, bond_2, bond_3], unit_cell, lattice)
    N = nsites(unit_cell, lattice)

    # construct hopping matrix
    K = zeros(typeof(t), N, N)
    for n in axes(neighbor_table, 2)
        j = neighbor_table[1,n]
        i = neighbor_table[2,n]
        K[i,j] = -t
        K[j,i] = -conj(t)
    end

    # arrays of hopping amplitudes
    t1 = fill(t, lattice.L...)
    t2 = fill(t, lattice.L...)
    t3 = fill(t, lattice.L...)

    # construct diagonal on-site energy matrix
    V = fill(-μ, N)

    # hamiltonian matrix
    H = K + Diagonal(V)

    # diagonlize Hamiltonian matrix
    ϵ, U = eigen(H)

    # calculate equal-time Green's function
    G00 = retarded_greens(0.0, β, ϵ, U)[1]
    Gττ = G00

    # check that the total particle number ⟨N⟩ is measured correctly
    @test measure_N(G00) ≈ N/2
    @test measure_N(G00, 1, unit_cell) ≈ N/4
    @test measure_N(G00, 2, unit_cell) ≈ N/4

    # calculate density correlation at τ = 0
    DD0 = zeros(Complex{Float64}, lattice.L...)
    Gτ0 = retarded_greens(0.0, β, ϵ, U)[1]
    G0τ = advanced_greens(0.0, β, ϵ, U)[1]
    density_correlation!(DD0, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)

    # calculate density correlation at τ = β
    DDβ = zeros(Complex{Float64}, lattice.L...)
    Gτ0 = retarded_greens(β, β, ϵ, U)[1]
    G0τ = advanced_greens(β, β, ϵ, U)[1]
    density_correlation!(DDβ, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)

    # make sure density correlation D(0,r) ≈ D(β,r)
    @test DD0 ≈ DDβ

    # # make on-site density correlation is correct
    @test DD0[1,1] ≈ 1.5

    # make sure two methods for calculating ⟨N²⟩ agree
    DD0 = zeros(Complex{Float64}, lattice.L...)
    Gτ0 = retarded_greens(0.0, β, ϵ, U)[1]
    G0τ = advanced_greens(0.0, β, ϵ, U)[1]
    density_correlation!(DD0, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
    density_correlation!(DD0, 2, 2, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
    density_correlation!(DD0, 1, 2, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
    density_correlation!(DD0, 2, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
    @test measure_Nsqrd(G00, G00) ≈ real(lattice.N*sum(DD0))

    # initialize correlation containers
    G = zeros(Complex{Float64}, lattice.L...)
    DD = zeros(Complex{Float64}, lattice.L...)
    PP = zeros(Complex{Float64}, lattice.L...)
    SzSz = zeros(Complex{Float64}, lattice.L...)
    SxSx = zeros(Complex{Float64}, lattice.L...)
    BB = zeros(Complex{Float64}, lattice.L...)
    CC = zeros(Complex{Float64}, lattice.L...)

    # iterate of possible imaginary time displacements
    @testset for l in 0:Lτ

        # calculate the imaginary time displacement
        τ = Δτ * l

        # calculate analytic time-displaced green's function matrices
        Gτ0 = retarded_greens(τ, β, ϵ, U)[1]
        G0τ = advanced_greens(τ, β, ϵ, U)[1]

        # measure greens function
        fill!(G, 0)
        greens!(G, 1, 1, unit_cell, lattice, Gτ0, 1.0)

        # make sure spin-x and spin-y measurements agree
        fill!(SzSz, 0)
        spin_z_correlation!(SzSz, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
        fill!(SxSx, 0)
        spin_x_correlation!(SxSx, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gτ0, G0τ, 1.0)
        @test SzSz ≈ SxSx
        fill!(SzSz, 0)
        spin_z_correlation!(SzSz, 2, 2, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
        fill!(SxSx, 0)
        spin_x_correlation!(SxSx, 2, 2, unit_cell, lattice, Gτ0, G0τ, Gτ0, G0τ, 1.0)
        @test SzSz ≈ SxSx
        fill!(SzSz, 0)
        spin_z_correlation!(SzSz, 1, 2, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
        fill!(SxSx, 0)
        spin_x_correlation!(SxSx, 1, 2, unit_cell, lattice, Gτ0, G0τ, Gτ0, G0τ, 1.0)
        @test SzSz ≈ SxSx
        fill!(SzSz, 0)
        spin_z_correlation!(SzSz, 2, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
        fill!(SxSx, 0)
        spin_x_correlation!(SxSx, 2, 1, unit_cell, lattice, Gτ0, G0τ, Gτ0, G0τ, 1.0)
        @test SzSz ≈ SxSx

        # measure bond correlation function
        fill!(BB, 0)
        bond_correlation!(BB, bond_1, bond_1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)

        # measure pair correlation function
        fill!(PP, 0)
        pair_correlation!(PP, bond_1, bond_1, unit_cell, lattice, Gτ0, Gτ0, 1.0)

        # measure density correlation function
        fill!(DD, 0)
        density_correlation!(DD, 1, 1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)

        # measure current correlation function
        fill!(CC, 0)
        current_correlation!(CC, bond_1, bond_1, t1, t1, t1, t1, unit_cell, lattice, Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00, 1.0)
    end

    # Tests based on exact identities that do not rely on Wick's theorem. The exact reference values
    # use only the fact that the non-interacting Hamiltonian is diagonal in its eigenmodes, whose
    # occupations n_k are independent with ⟨n_k⟩ = f(ϵ_k) and Var(n_k) = f(ϵ_k)⋅(1-f(ϵ_k)).
    @testset "exact identities" begin

        # number of unit cells
        Nc = lattice.N

        # fermi occupations of the single-particle eigenmodes (same for both spin species)
        f = fermi.(ϵ, β)

        # analytic time-displaced green's function matrices for every τ = l⋅Δτ
        Gτ0s = [retarded_greens(Δτ*l, β, ϵ, U)[1] for l in 0:Lτ]
        G0τs = [advanced_greens(Δτ*l, β, ϵ, U)[1] for l in 0:Lτ]

        # helpers that evaluate correlation functions at τ = l⋅Δτ
        function density_l(l, a, b)
            C = zeros(Complex{Float64}, lattice.L...)
            density_correlation!(C, a, b, unit_cell, lattice, Gτ0s[l+1], G0τs[l+1], Gττ, G00, Gτ0s[l+1], G0τs[l+1], Gττ, G00, 1.0)
            return C
        end
        function spin_z_l(l, a, b)
            C = zeros(Complex{Float64}, lattice.L...)
            spin_z_correlation!(C, a, b, unit_cell, lattice, Gτ0s[l+1], G0τs[l+1], Gττ, G00, Gτ0s[l+1], G0τs[l+1], Gττ, G00, 1.0)
            return C
        end
        function spin_x_l(l, a, b)
            C = zeros(Complex{Float64}, lattice.L...)
            spin_x_correlation!(C, a, b, unit_cell, lattice, Gτ0s[l+1], G0τs[l+1], Gτ0s[l+1], G0τs[l+1], 1.0)
            return C
        end
        function bond_l(l, b′, b″)
            C = zeros(Complex{Float64}, lattice.L...)
            bond_correlation!(C, b′, b″, unit_cell, lattice, Gτ0s[l+1], G0τs[l+1], Gττ, G00, Gτ0s[l+1], G0τs[l+1], Gττ, G00, 1.0)
            return C
        end

        bonds = (bond_1, bond_2, bond_3)
        orbital_pairs = ((1,1), (1,2), (2,1), (2,2))

        # Conserved total particle number: since [H,N̂] = 0, ⟨N̂(τ)N̂(0)⟩ = ⟨N̂²⟩ for all τ, where
        # ⟨N̂²⟩ = ⟨N̂⟩² + Var(N̂), with ⟨N̂⟩ = 2∑ₖf(ϵₖ) and Var(N̂) = 2∑ₖf(ϵₖ)(1-f(ϵₖ)) summing over both spins.
        # Also ⟨N̂(τ)N̂(0)⟩ = Nc ⋅ ∑_{a,b,r} D_r^{a,b}(τ).
        N²_exact = (2*sum(f))^2 + 2*sum(@. f*(1-f))
        @testset "⟨N(τ)N(0)⟩ = ⟨N²⟩, τ = $(Δτ*l)" for l in 0:Lτ
            N²_meas = Nc * sum(sum(density_l(l, a, b)) for (a,b) in orbital_pairs)
            @test N²_meas ≈ N²_exact
        end

        # Conserved total spin: ⟨Ŝz(τ)Ŝz(0)⟩ = ⟨Ŝz²⟩ = Var(N̂↑ - N̂↓)/4 = ∑ₖf(ϵₖ)(1-f(ϵₖ))/2 for all τ,
        # and by spin-rotation symmetry the same holds for Ŝx.
        Sz²_exact = sum(@. f*(1-f))/2
        @testset "⟨S(τ)S(0)⟩ = ⟨S²⟩, τ = $(Δτ*l)" for l in 0:Lτ
            Sz²_meas = Nc * sum(sum(spin_z_l(l, a, b)) for (a,b) in orbital_pairs)
            Sx²_meas = Nc * sum(sum(spin_x_l(l, a, b)) for (a,b) in orbital_pairs)
            @test Sz²_meas ≈ Sz²_exact
            @test Sx²_meas ≈ Sz²_exact
        end

        # Conserved energy: with μ = 0 the Hamiltonian is Ĥ = -t ∑_{b,i} B̂_{b,i}, summing over the three
        # nearest-neighbor bonds b, where B̂ is the (spin-summed) bond operator. Since [Ĥ,Ĥ] = 0,
        # ⟨Ĥ(τ)Ĥ(0)⟩ = t² Nc ∑_{b′,b″,r} B_r^{b′,b″}(τ) must equal ⟨Ĥ²⟩ = ⟨Ĥ⟩² + Var(Ĥ) for all τ,
        # where ⟨Ĥ⟩ = 2∑ₖϵₖf(ϵₖ) and Var(Ĥ) = 2∑ₖϵₖ²f(ϵₖ)(1-f(ϵₖ)).
        H²_exact = (2*sum(@. ϵ*f))^2 + 2*sum(@. ϵ^2*f*(1-f))
        @testset "⟨H(τ)H(0)⟩ = ⟨H²⟩, τ = $(Δτ*l)" for l in 0:Lτ
            H²_meas = abs2(t) * Nc * sum(sum(bond_l(l, b′, b″)) for b′ in bonds, b″ in bonds)
            @test H²_meas ≈ H²_exact
        end

        # τ ↔ β-τ symmetry: for a real Hamiltonian and operators that are real symmetric matrices in the
        # occupation-number basis, C_AB(β-τ) = C_BA(τ) = C_AB(τ), so for every displacement r
        # C_r(τ) = C_r(β-τ). This holds for the density, spin and (real hopping) bond correlations.
        @testset "C(τ) = C(β-τ), τ = $(Δτ*l)" for l in 0:Lτ
            for (a,b) in orbital_pairs
                @test density_l(l, a, b) ≈ density_l(Lτ-l, a, b)
                @test spin_z_l(l, a, b) ≈ spin_z_l(Lτ-l, a, b)
                @test spin_x_l(l, a, b) ≈ spin_x_l(Lτ-l, a, b)
            end
            for b′ in bonds, b″ in bonds
                @test bond_l(l, b′, b″) ≈ bond_l(Lτ-l, b′, b″)
            end
        end

        # Exchange symmetry: combining C_AB(β-τ) = C_BA(τ) with C_AB(β-τ) = C_AB(τ) (see above) gives the
        # r-resolved relation C_r^{A,B}(τ) = C_{-r}^{B,A}(τ), relating measurements with the operators swapped.
        neg(C) = circshift(reverse(C), ntuple(_ -> 1, ndims(C)))  # C_r → C_{-r} on the periodic lattice
        @testset "C_r^{AB}(τ) = C_{-r}^{BA}(τ), τ = $(Δτ*l)" for l in 0:Lτ
            for (a,b) in orbital_pairs
                @test density_l(l, a, b) ≈ neg(density_l(l, b, a))
                @test spin_z_l(l, a, b) ≈ neg(spin_z_l(l, b, a))
                @test spin_x_l(l, a, b) ≈ neg(spin_x_l(l, b, a))
            end
            for b′ in bonds, b″ in bonds
                @test bond_l(l, b′, b″) ≈ neg(bond_l(l, b″, b′))
            end
        end

        # Gauge invariance of the current correlation: the unitary transformation ĉ_{σ,i} → exp(iθ_{σ,i})ĉ_{σ,i}
        # maps Gσ → Φσ⋅Gσ⋅Φσ† with Φσ = diag(exp(iθ_σ)), and a hopping t on the bond from (b,i) to (a,i+r) to
        # t⋅exp(i(θ_{σ,a,i+r} - θ_{σ,b,i})). The current correlation must be unchanged. With random,
        # spin-dependent phases this exercises the complex conjugation of the hopping amplitudes.
        θup = 2π .* rand(N)
        θdn = 2π .* rand(N)
        Φup = Diagonal(exp.(im .* θup))
        Φdn = Diagonal(exp.(im .* θdn))
        n_orb = unit_cell.n
        cells = CartesianIndices(Tuple(lattice.L))
        site(orb, cell) = (LinearIndices(cells)[cell] - 1) * n_orb + orb
        shift(cell, r) = CartesianIndex(mod1.(Tuple(cell) .+ Tuple(r), Tuple(lattice.L)))
        function gauged_hopping(bond, θ)
            b, a = bond.orbitals
            return [t * exp(im*(θ[site(a, shift(cell, bond.displacement))] - θ[site(b, cell)])) for cell in cells]
        end
        Gup00_g, Gdn00_g = Φup*G00*Φup', Φdn*G00*Φdn'
        @testset "gauge invariance of current correlation, τ = $(Δτ*l)" for l in 0:Lτ
            Gτ0, G0τ = Gτ0s[l+1], G0τs[l+1]
            Gupτ0_g, Gup0τ_g = Φup*Gτ0*Φup', Φup*G0τ*Φup'
            Gdnτ0_g, Gdn0τ_g = Φdn*Gτ0*Φdn', Φdn*G0τ*Φdn'
            for b′ in bonds, b″ in bonds
                # reference: real hopping, untransformed green's functions
                t′ = fill(complex(t), lattice.L...)
                t″ = fill(complex(t), lattice.L...)
                CC_ref = zeros(Complex{Float64}, lattice.L...)
                current_correlation!(CC_ref, b′, b″, t′, t″, t′, t″, unit_cell, lattice,
                                     complex.(Gτ0), complex.(G0τ), complex.(Gττ), complex.(G00),
                                     complex.(Gτ0), complex.(G0τ), complex.(Gττ), complex.(G00), 1.0)
                # gauge transformed hopping and green's functions
                CC_g = zeros(Complex{Float64}, lattice.L...)
                current_correlation!(CC_g, b′, b″,
                                     gauged_hopping(b′, θup), gauged_hopping(b″, θup),
                                     gauged_hopping(b′, θdn), gauged_hopping(b″, θdn),
                                     unit_cell, lattice,
                                     Gupτ0_g, Gup0τ_g, Gup00_g, Gup00_g,
                                     Gdnτ0_g, Gdn0τ_g, Gdn00_g, Gdn00_g, 1.0)
                @test CC_g ≈ CC_ref
                # the reference itself must be non-trivial for the comparison to mean anything
                @test maximum(abs, CC_ref) > 1e-3
            end
        end
    end

    # on-site bonds (same orbital, zero displacement) are rejected by the bond and current correlations,
    # in either position, before anything is written to the output array
    @testset "on-site bonds are rejected" begin
        onsite = Bond((1,1), [0,0])
        Gs = complex.((Gτ0, G0τ, Gττ, G00, Gτ0, G0τ, Gττ, G00))
        tc = fill(complex(t), lattice.L...)
        for (b′, b″) in ((onsite, bond_1), (bond_1, onsite))
            C = zeros(Complex{Float64}, lattice.L...)
            @test_throws ArgumentError bond_correlation!(C, b′, b″, unit_cell, lattice, Gs..., 1.0)
            @test iszero(C)
            @test_throws ArgumentError current_correlation!(C, b′, b″, tc, tc, tc, tc, unit_cell, lattice, Gs..., 1.0)
            @test iszero(C)
        end
    end

    # run a simple test for jackknife verifying that is reproduces the mean and
    # standard deviation of the mean correctly
    r = rand(100)
    r̄ = mean(r)
    Δr = std(r)/sqrt(length(r))
    r̄_jackknife, Δr_jackknife = jackknife(identity, r)
    @test r̄ ≈ r̄_jackknife
    @test Δr ≈ Δr_jackknife

    # Run a test to make sure cubic spline transforming fermionic Correlation from
    # imaginary-time to Matsubara frequency is working correctly
    ϵ = 1.1
    β = 5.4
    Δτ = 0.1
    Lτ = round(Int, β/Δτ)
    τ = collect(range(start=0, stop=β, length=Lτ+1))
    Gτ = @. inv(exp(τ*ϵ) + exp((τ-β)*ϵ))
    Nωn = 4*Lτ
    n = collect(-Nωn:(Nωn-1))
    ωn = @. (2n+1)*π/β
    Gωn = @. inv(ϵ - im*ωn)
    Gωn_int = zero(Gωn)
    cubic_spline_τ_to_ωn!(Gωn_int, Gτ, β, Δτ, spline_type = "C2")
    ΔGωn = @. Gωn_int - Gωn
    @test maximum(@. abs(real(ΔGωn)/real(Gωn)) ) < 1e-3
    @test maximum(@. abs(imag(ΔGωn)/imag(Gωn)) ) < 1e-3

    # println("length(Gτ) = ", length(Gτ))
    # println("length(Gωn) = ", length(Gωn))

    # Run a test to make sure cubic spline transforming fermionic Correlation from
    # imaginary-time to Matsubara frequency is working correctly
    ϵ = 1.1
    β = 5.5
    Δτ = 0.1
    Lτ = round(Int, β/Δτ)
    τ = collect(range(start=0, stop=β, length=Lτ+1))
    Gτ = @. inv(exp(τ*ϵ) + exp((τ-β)*ϵ))
    Nωn = 4*Lτ
    n = collect(-Nωn:(Nωn-1))
    ωn = @. (2n+1)*π/β
    Gωn = @. inv(ϵ - im*ωn)
    Gωn_int = zero(Gωn)
    cubic_spline_τ_to_ωn!(Gωn_int, Gτ, β, Δτ, spline_type = "C2")
    ΔGωn = @. Gωn_int - Gωn
    @test maximum(@. abs(real(ΔGωn)/real(Gωn)) ) < 1e-3
    @test maximum(@. abs(imag(ΔGωn)/imag(Gωn)) ) < 1e-3

    # println("length(Gτ) = ", length(Gτ))
    # println("length(Gωn) = ", length(Gωn))

    # Run a test to make sure cubic spline transforming bosonic correlation from
    # imaginary-time to Matsubara frequency is working correctly
    ω = 1.1
    β = 5.4
    Δτ = 0.1
    Lτ = round(Int, β/Δτ)
    τ = collect(range(start=0, stop=β, length=Lτ+1))
    Bτ = @. inv(exp(τ*ω) - exp((τ-β)*ω)) - inv(exp(-τ*ω) - exp(-(τ-β)*ω))
    Nωn = 4*Lτ-1
    n = collect(-Nωn:Nωn)
    ωn = @. 2n*π/β
    Bωn = zeros(Complex{Float64}, length(ωn))
    @. Bωn = (2*ω)/(ω^2 + ωn^2)
    Bωn_int = zero(Bωn)
    cubic_spline_τ_to_ωn!(Bωn_int, Bτ, β, Δτ, spline_type = "C2")
    ΔBωn = @. Bωn_int - Bωn
    @test maximum(@. abs(real(ΔBωn)/real(Bωn)) ) < 1e-3

    # println("length(Bτ) = ", length(Bτ))
    # println("length(Bωn) = ", length(Bωn))

    # Run a test to make sure cubic spline transforming bosonic correlation from
    # imaginary-time to Matsubara frequency is working correctly
    ω = 1.1
    β = 5.5
    Δτ = 0.1
    Lτ = round(Int, β/Δτ)
    τ = collect(range(start=0, stop=β, length=Lτ+1))
    Bτ = @. inv(exp(τ*ω) - exp((τ-β)*ω)) - inv(exp(-τ*ω) - exp(-(τ-β)*ω))
    Nωn = 4*Lτ-1
    n = collect(-Nωn:Nωn)
    ωn = @. 2n*π/β
    Bωn = zeros(Complex{Float64}, length(ωn))
    @. Bωn = (2*ω)/(ω^2 + ωn^2)
    Bωn_int = zero(Bωn)
    cubic_spline_τ_to_ωn!(Bωn_int, Bτ, β, Δτ, spline_type = "C2")
    ΔBωn = @. Bωn_int - Bωn
    @test maximum(@. abs(real(ΔBωn)/real(Bωn)) ) < 1e-3

    # println("length(Bτ) = ", length(Bτ))
    # println("length(Bωn) = ", length(Bωn))

    # Check if jackknife cubic spline transform is working correctly
    ϵ = 1.1
    β = 5.4
    Δτ = 0.1
    Lτ = round(Int, β/Δτ)
    τ = collect(range(start=0, stop=β, length=Lτ+1))
    Gτ = @. inv(exp(τ*ϵ) + exp((τ-β)*ϵ))
    Gτ = stack((Gτ for i in 1:10))
    Nωn = 4*Lτ
    n = collect(-Nωn:(Nωn-1))
    ωn = @. (2n+1)*π/β
    Gωn = @. inv(ϵ - im*ωn)
    Gωn_int = zero(Gωn)
    ΔGωn_int =  jackknife_cubic_spline_τ_to_ωn!(Gωn_int, Gτ, β, Δτ, spline_type = "C2", return_covariance_matrix = false)
    ΔGωn = @. Gωn_int - Gωn
    @test maximum(@. abs(real(ΔGωn)/real(Gωn)) ) < 1e-3
    @test maximum(@. abs(imag(ΔGωn)/imag(Gωn)) ) < 1e-3
    Gωn_int = zero(Gωn)
    ΔGωn_int =  jackknife_cubic_spline_τ_to_ωn!(Gωn_int, Gτ, β, Δτ, spline_type = "C2", return_covariance_matrix = true)
    ΔGωn = @. Gωn_int - Gωn
    @test maximum(@. abs(real(ΔGωn)/real(Gωn)) ) < 1e-3
    @test maximum(@. abs(imag(ΔGωn)/imag(Gωn)) ) < 1e-3
end
