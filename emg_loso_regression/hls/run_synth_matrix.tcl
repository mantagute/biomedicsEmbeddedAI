# run_synth_matrix.tcl
# ====================
# Script automatizado Vitis HLS (execução em lote no servidor Linux):
#   vitis_hls -f hls/run_synth_matrix.tcl
#
# Variáveis de ambiente opcionais:
#   CLOCK_NS=10   (período alvo em ns; padrão 10 ns = 100 MHz)
#   RUN_CSIM=1    (1 = roda C-Simulation antes de sintetizar)
#   RUN_COSIM=0   (1 = roda RTL Co-Simulation)
#   RUN_IMPL=0    (1 = roda Vivado Place & Route via export_design -flow impl)

set script_dir [file dirname [file normalize [info script]]]
set build_root [file join $script_dir "hls_build"]
file mkdir $build_root
# Windows/Vitis HLS 2024.2: caminhos absolutos em add_files quebram o csynth.
# Entramos na pasta dos fontes e usamos nomes relativos.
cd $script_dir

proc get_env_default {var_name default_val} {
    if {[info exists ::env($var_name)] && $::env($var_name) ne ""} {
        return $::env($var_name)
    }
    return $default_val
}

set clock_ns  [get_env_default "CLOCK_NS"  "10"]
set run_csim  [get_env_default "RUN_CSIM"  "1"]
set run_cosim [get_env_default "RUN_COSIM" "0"]
set run_impl  [get_env_default "RUN_IMPL"  "0"]

# Plataformas FPGA (Item 3): Zynq-7010, Zynq-7020, ZCU104
set boards {
    {zynq7010 xc7z010clg400-1}
    {zynq7020 xc7z020clg400-1}
    {zcu104   xczu7ev-ffvc1156-2-e}
}

# Kernels principais (sempre incluídos)
set models {
    {biomlp_temporal biomlp_temporal_infer biomlp_temporal.cpp tb_biomlp_temporal.cpp}
    {ridge_temporal  ridge_temporal_infer  ridge_temporal.cpp  tb_ridge_temporal.cpp}
}

# Inclui TopographicCNN2D automaticamente se os headers tiverem sido exportados
set cnn_weights [file join $script_dir "cnn2d_weights.h"]
set cnn_golden  [file join $script_dir "golden_sample.h"]
if {[file exists $cnn_weights] && [file exists $cnn_golden]} {
    lappend models {topographic_cnn2d topographic_cnn2d_infer topographic_cnn2d.cpp tb_topographic_cnn2d.cpp}
} else {
    puts "INFO: topographic_cnn2d pulado (cnn2d_weights.h / golden_sample.h ausentes)."
}

# Filtro opcional: BOARDS=zynq7020 (lista separada por virgula). Padrao: todas.
set boards_sel [get_env_default "BOARDS" ""]
if {$boards_sel ne ""} {
    set sel [split $boards_sel ","]
    set filtered {}
    foreach b $boards { if {[lindex $b 0] in $sel} { lappend filtered $b } }
    set boards $filtered
}
# EXPORT_IP=1 exporta o IP (ip_catalog) para uso no Vivado
set export_ip [get_env_default "EXPORT_IP" "0"]

foreach model_spec $models {
    lassign $model_spec m_name top_fn src_file tb_file
    set prj_dir [file join $build_root "prj_${m_name}"]
    set src_path $src_file
    set tb_path  $tb_file

    puts "=================================================================="
    puts "Projeto: $prj_dir | Top: $top_fn | Clock: ${clock_ns} ns"
    puts "=================================================================="

    open_project -reset $prj_dir

    foreach board_spec $boards {
        lassign $board_spec b_name b_part
        set sol_name "sol_${b_name}"
        puts "--> Sintetizando $m_name em $b_name ($b_part)..."

        open_solution -reset $sol_name
        set_top $top_fn
        add_files $src_path -cflags "-D__VITIS_HLS__ -std=c++17"
        add_files -tb $tb_path -cflags "-D__VITIS_HLS__ -std=c++17"
        set_part $b_part
        create_clock -period $clock_ns -name default

        if {$run_csim == 1} {
            if {[catch {csim_design} err]} {
                puts "WARN: csim_design falhou em $m_name / $b_name: $err"
            }
        }

        if {[catch {csynth_design} err]} {
            puts "WARN: csynth_design falhou em $m_name / $b_name: $err"
            continue
        }

        if {$run_cosim == 1} {
            if {[catch {cosim_design} err]} {
                puts "WARN: cosim_design falhou em $m_name / $b_name: $err"
            }
        }

        if {$export_ip == 1 && $run_impl != 1} {
            if {[catch {export_design -format ip_catalog} err]} {
                puts "WARN: export_design falhou em $m_name / $b_name: $err"
            }
        }

        if {$run_impl == 1} {
            if {[catch {export_design -format ip_catalog -flow impl} err]} {
                puts "WARN: export_design -flow impl falhou em $m_name / $b_name: $err"
            }
        }
    }

    close_project
}

puts "=================================================================="
puts "Matriz Vitis HLS concluida! Rode:"
puts "  python scripts/parse_hls_reports.py --build-dir $build_root"
puts "=================================================================="
exit
