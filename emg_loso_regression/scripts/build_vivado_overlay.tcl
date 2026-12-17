# build_vivado_overlay.tcl
# ========================
# Constrói overlays PYNQ (Vivado 2024.2) para a Zybo Z7-20 (xc7z020clg400-1)
# sem depender de board_files externos.
#
# Uso (a partir de emg_loso_regression/, com settings64.bat carregado):
#   vivado -mode batch -source scripts/build_vivado_overlay.tcl
#
# Variáveis de ambiente opcionais:
#   MODEL=all       (all | mld | biomlp_temporal | ridge_temporal | mld_biomlp_temporal | mld_ridge_temporal | mld_e2e_ridge; padrão: all)
#   CLK_MHZ=50      (frequência do FCLK_CLK0 em MHz; padrão: 50)
#   JOBS=4          (threads de síntese/implementação; padrão: 4)

set script_dir [file dirname [file normalize [info script]]]
set repo_dir   [file normalize [file join $script_dir ".."]]
set hls_dir    [file join $repo_dir "hls"]
set build_root [file join $hls_dir "vivado_build"]
set out_root   [file join $hls_dir "pynq_overlays"]

file mkdir $build_root
file mkdir $out_root

proc get_env_default {var_name default_val} {
    if {[info exists ::env($var_name)] && $::env($var_name) ne ""} {
        return $::env($var_name)
    }
    return $default_val
}

proc find_first_file {root_dir pattern} {
    foreach f [glob -nocomplain -directory $root_dir $pattern] {
        if {[file isfile $f]} {
            return $f
        }
    }
    foreach sub [glob -nocomplain -directory $root_dir -types d *] {
        set found [find_first_file $sub $pattern]
        if {$found ne ""} {
            return $found
        }
    }
    return ""
}

set model_sel [get_env_default "MODEL"   "all"]
set clk_mhz   [get_env_default "CLK_MHZ" "50"]
set jobs      [get_env_default "JOBS"    "4"]

set all_models {
    {biomlp_temporal     bio  biomlp_temporal_infer     0}
    {ridge_temporal      rdg  ridge_temporal_infer      0}
    {mld_biomlp_temporal mbio mld_biomlp_temporal_infer 0}
    {mld_ridge_temporal  mrdg mld_ridge_temporal_infer  0}
    {mld_e2e_ridge       me2e mld_e2e_ridge_infer       1}
}

set models {}
foreach m $all_models {
    set m_name [lindex $m 0]
    if {$model_sel eq "all" || $model_sel eq $m_name || ($model_sel eq "mld" && [string match "mld_*" $m_name])} {
        lappend models $m
    }
}

if {[llength $models] == 0} {
    puts "ERROR: MODEL='$model_sel' invalido. Use 'all', 'mld', 'biomlp_temporal', 'ridge_temporal', 'mld_biomlp_temporal', 'mld_ridge_temporal' ou 'mld_e2e_ridge'."
    exit 1
}

foreach spec $models {
    lassign $spec m_name short_name top_fn use_hp0
    set ip_repo [file join $hls_dir "hls_build" $m_name "hls" "impl" "ip"]
    set comp_xml [file join $ip_repo "component.xml"]

    if {![file exists $comp_xml]} {
        puts "ERROR: IP empacotado nao encontrado em '$ip_repo' (component.xml ausente)."
        puts "       Rode antes: v++ -c --mode hls --config hls/${m_name}.cfg --work_dir hls/hls_build/${m_name}"
        continue
    }

    set prj_name "v_${short_name}"
    set prj_dir  [file join $build_root $prj_name]
    set out_dir  [file join $out_root $m_name]
    file mkdir $out_dir

    puts "=================================================================="
    puts "Vivado Overlay: $m_name ($top_fn) | Part: xc7z020clg400-1 | Clock: ${clk_mhz} MHz"
    puts "Projeto: $prj_dir"
    puts "=================================================================="

    create_project -force $prj_name $prj_dir -part xc7z020clg400-1
    set_property ip_repo_paths [list $ip_repo] [current_project]
    update_ip_catalog -rebuild

    create_bd_design "design_1"

    # PS7 para Zybo Z7-20 (cristal 33.333333 MHz; DDR/MIO ja inicializados pelo FSBL/PYNQ)
    set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
    set ps7_cfg [list \
        CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
        CONFIG.PCW_USE_M_AXI_GP0 {1} \
        CONFIG.PCW_EN_CLK0_PORT {1} \
        CONFIG.PCW_EN_RST0_PORT {1} \
        CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clk_mhz \
    ]
    if {$use_hp0 == 1} {
        lappend ps7_cfg CONFIG.PCW_USE_S_AXI_HP0 {1}
    }
    set_property -dict $ps7_cfg $ps7

    # IP HLS empacotado
    set ip_cell_name "${top_fn}_0"
    set hls_ip [create_bd_cell -type ip -vlnv "xilinx.com:hls:${top_fn}:1.0" $ip_cell_name]

    # Conexao automatica AXI4-Lite (CTRL) + Interconnect + ProcSysReset + Address Map
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master {Auto} \
        Clk_slave {Auto} \
        Clk_xbar {Auto} \
        Master {/ps7/M_AXI_GP0} \
        Slave "/${ip_cell_name}/s_axi_CTRL" \
        ddr_seg {Auto} \
        intc_ip {New AXI Interconnect} \
        master_apm {0} \
    ] [get_bd_intf_pins "${ip_cell_name}/s_axi_CTRL"]

    # Conexao AXI4 High-Performance Master (m_axi GMEM -> S_AXI_HP0 DDR) para kernels E2E
    if {$use_hp0 == 1} {
        apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
            Clk_master {Auto} \
            Clk_slave {Auto} \
            Clk_xbar {Auto} \
            Master "/${ip_cell_name}/m_axi_GMEM" \
            Slave {/ps7/S_AXI_HP0} \
            ddr_seg {Auto} \
            intc_ip {New AXI Interconnect} \
            master_apm {0} \
        ] [get_bd_intf_pins "/ps7/S_AXI_HP0"]
        if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins ps7/S_AXI_HP0_ACLK]]] == 0} {
            connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/S_AXI_HP0_ACLK]
        }
    }

    # Garante que ps7/M_AXI_GP0_ACLK esteja conectado a ps7/FCLK_CLK0
    if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins ps7/M_AXI_GP0_ACLK]]] == 0} {
        connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/M_AXI_GP0_ACLK]
    }

    validate_bd_design
    save_bd_design

    set bd_file [get_files *design_1.bd]
    set wrapper_files [make_wrapper -files $bd_file -top]
    add_files -norecurse $wrapper_files
    set_property top design_1_wrapper [current_fileset]
    update_compile_order -fileset sources_1

    launch_runs impl_1 -to_step write_bitstream -jobs $jobs
    wait_on_run impl_1

    set impl_progress [get_property PROGRESS [get_runs impl_1]]
    set impl_status   [get_property STATUS   [get_runs impl_1]]
    puts "impl_1 STATUS='$impl_status' PROGRESS='$impl_progress'"
    if {$impl_progress ne "100%"} {
        puts "ERROR: impl_1 nao atingiu 100% para $m_name ($impl_status)."
        close_project
        continue
    }

    open_run impl_1
    report_utilization    -file [file join $out_dir "${m_name}_utilization.rpt"]
    report_timing_summary -file [file join $out_dir "${m_name}_timing.rpt"]
    report_power          -file [file join $out_dir "${m_name}_power.rpt"]

    # Copia .bit
    set bit_src [file join $prj_dir "${prj_name}.runs" "impl_1" "design_1_wrapper.bit"]
    if {![file exists $bit_src]} {
        set bit_src [find_first_file $prj_dir "*.bit"]
    }
    if {$bit_src ne "" && [file exists $bit_src]} {
        file copy -force $bit_src [file join $out_dir "${m_name}.bit"]
    } else {
        puts "WARN: Bitstream .bit nao encontrado para $m_name."
    }

    # Copia .hwh (obrigatorio para pynq.Overlay)
    set hwh_src [file join $prj_dir "${prj_name}.gen" "sources_1" "bd" "design_1" "hw_handoff" "design_1.hwh"]
    if {![file exists $hwh_src]} {
        set hwh_src [find_first_file $prj_dir "*.hwh"]
    }
    if {$hwh_src ne "" && [file exists $hwh_src]} {
        file copy -force $hwh_src [file join $out_dir "${m_name}.hwh"]
    } else {
        puts "WARN: Arquivo .hwh nao encontrado para $m_name."
    }

    # Copia header de registradores gerado pelo HLS (x*_hw.h)
    set drivers_dir [file join $ip_repo "drivers"]
    set hw_h_src ""
    if {[file isdirectory $drivers_dir]} {
        set hw_h_src [find_first_file $drivers_dir "x*_hw.h"]
    }
    if {$hw_h_src ne "" && [file exists $hw_h_src]} {
        file copy -force $hw_h_src [file join $out_dir "${m_name}_hw.h"]
    } else {
        puts "WARN: Header x*_hw.h nao encontrado em '$drivers_dir'."
    }

    close_project

    puts "Overlay gerado em: $out_dir"
    puts "  - ${m_name}.bit"
    puts "  - ${m_name}.hwh"
    puts "  - ${m_name}_hw.h"
    puts "  - ${m_name}_{utilization,timing,power}.rpt"
}

puts "=================================================================="
puts "Build de overlays Vivado concluido!"
puts "=================================================================="
exit
