// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// 调度视图下的外层广播：广播侧由循环体内的 load/remove_pad 每轮重新产生
// （`1x...` 的 tile 落进与目的相同的 buffer），逐元素算子先读后写，原地复用安全。
// 判据要在“广播源是循环不变量”与“源在循环内每轮重算”之间区分，后者不能要求不同存储。
// 这份 IR 取自真实失败现场（`afir.maximum` 的广播侧 repeats=1/stride=0 且与目的同 buffer），
// 收敛后作为回归输入。
// RUN: af-opt --afir-select-implementation --target=Ascend910_9362 %s | FileCheck %s --check-prefix=SELECT
// RUN: af-opt --afir-select-implementation --convert-afir-to-ascendc --afir-gen-tiling-data --afir-gen-kernel-entry --target=Ascend910_9362 %s | FileCheck %s --check-prefix=LOWER
#map = affine_map<(d0, d1, d2) -> ()>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> ()>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @autofused_maximum_9812a64a50cfa670fe14fcdebac2ad22_subgraph0_plan0 attributes {afir.cube_type = -1 : i64, afir.enable_group_parallel = false, afir.is_reduce_mem_reuse = false, afir.module_kind = "plan", afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>, afplan.candidate = #afplan.candidate<subgraph = 0, plan = 0>, afplan.stages = #afplan.stages<template_counts = [2]>, autofuse.kernel_task_type = "KERNEL_TYPE_AIV_ONLY"} {
  func.func private @stage0_template0(%arg0: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>}, %arg1: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>}, %arg2: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>}, %arg3: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>}, %arg4: !emitasc.py_struct<"TilingData", [i64, i64, i64, i64, i64, i64], ["block_dim", "a1t_size", "a0a1Tb_size", "q0_size", "q1_size", "q2_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {afir.arg_descs = [#afir.tensor_desc<role = <input>>, #afir.tensor_desc<role = <input>>, #afir.tensor_desc<role = <output>>], afir.asc_graph = #afir.asc_graph<tiling_key = 0,axes = [<id = 0, name = "a0", axis_type = Original, size = <"39">, align = <"1">, split_pair_other_id = 0>, <id = 1, name = "a1", axis_type = Original, size = <"3420">, align = <"1">, split_pair_other_id = 0>, <id = 2, name = "a1T", axis_type = TileOuter, size = <"Ceiling((3420 / (a1t_size)))">, align = <"1">, from = [1], split_pair_other_id = 3>, <id = 3, name = "a1t", axis_type = TileInner, size = <"a1t_size">, align = <"1">, from = [1], split_pair_other_id = 2>, <id = 4, name = "a0a1T", axis_type = Merged, size = <"(39 * Ceiling((3420 / (a1t_size))))">, align = <"1">, from = [0, 2], split_pair_other_id = 0>, <id = 5, name = "a0a1TB", axis_type = BlockOuter, size = <"Ceiling((39 * Ceiling((3420 / (a1t_size))) / (a0a1Tb_size)))">, align = <"1">, from = [4], split_pair_other_id = 6>, <id = 6, name = "a0a1Tb", axis_type = BlockInner, size = <"a0a1Tb_size">, align = <"1">, from = [4], split_pair_other_id = 5>], type = Compute, size_var = [<"a1t_size">, <"a0a1Tb_size">]>, afir.axis_bindings = [#afir.axis_binding<axis = 0, role = axis_index>, #afir.axis_binding<axis = 0, role = axis_size>, #afir.axis_binding<axis = 1, role = axis_size>, #afir.axis_binding<axis = 2, role = axis_index>, #afir.axis_binding<axis = 2, role = axis_size>, #afir.axis_binding<axis = 2, role = loop_size>, #afir.axis_binding<axis = 3, role = axis_size>, #afir.axis_binding<axis = 3, role = tail_size>, #afir.axis_binding<axis = 3, role = actual_size>, #afir.axis_binding<axis = 4, role = axis_index>, #afir.axis_binding<axis = 4, role = axis_size>, #afir.axis_binding<axis = 5, role = axis_index>, #afir.axis_binding<axis = 5, role = axis_size>, #afir.axis_binding<axis = 5, role = loop_size>, #afir.axis_binding<axis = 6, role = loop>, #afir.axis_binding<axis = 6, role = axis_size>, #afir.axis_binding<axis = 6, role = tail_size>, #afir.axis_binding<axis = 6, role = actual_size>], afir.double_buffer = false, afir.function_role = #afir.function_role<kernel_body>, afir.original_graph_name = "graph_hint_0_B0Y1_S0G0C0", afir.queue_ids = array<i64: 0, 1, 2>, afir.workspace_size = #afir.expr<"0">, afplan.variant = #afplan.variant<stage = 0, template = 0>, ascendc.aicore, ascendc.num_inputs = 3 : i32} {
    %0 = afir.tiling_param "a0a1Tb_size" {afir.axis_binding = #afir.axis_binding<axis = 6, role = axis_size>} : index
    %1 = afir.tiling_param "q0_size" : index
    %2 = afir.tiling_param "q2_size" : index
    %3 = afir.tiling_param "q1_size" : index
    %4 = afir.tiling_param "a1t_size" {afir.axis_binding = #afir.axis_binding<axis = 3, role = axis_size>} : index
    %5 = ascendc.pipe
    %6 = ascendc.queue : <vecin, 2>
    %c0 = arith.constant 0 : index
    %7 = arith.cmpi sgt, %1, %c0 : index
    cf.assert %7, "canonical resource size must be positive"
    %c0_0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %1, %c0_0 : index
    cf.assert %8, "resource size must be positive"
    %c2_i32 = arith.constant 2 : i32
    ascendc.pipe.init_queue %5, %6, %c2_i32, %1 : !ascendc.queue<vecin, 2>, i32, index
    %9 = ascendc.queue : <vecin, 2>
    %c0_1 = arith.constant 0 : index
    %10 = arith.cmpi sgt, %3, %c0_1 : index
    cf.assert %10, "canonical resource size must be positive"
    %c0_2 = arith.constant 0 : index
    %11 = arith.cmpi sgt, %3, %c0_2 : index
    cf.assert %11, "resource size must be positive"
    %c2_i32_3 = arith.constant 2 : i32
    ascendc.pipe.init_queue %5, %9, %c2_i32_3, %3 : !ascendc.queue<vecin, 2>, i32, index
    %12 = ascendc.queue : <vecout, 2>
    %c0_4 = arith.constant 0 : index
    %13 = arith.cmpi sgt, %2, %c0_4 : index
    cf.assert %13, "canonical resource size must be positive"
    %c0_5 = arith.constant 0 : index
    %14 = arith.cmpi sgt, %2, %c0_5 : index
    cf.assert %14, "resource size must be positive"
    %c2_i32_6 = arith.constant 2 : i32
    ascendc.pipe.init_queue %5, %12, %c2_i32_6, %2 : !ascendc.queue<vecout, 2>, i32, index
    %15 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %15, %arg0 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %16 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %16, %arg1 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %17 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %17, %arg2 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %c1 = arith.constant 1 : index
    %c0_7 = arith.constant 0 : index
    %18 = arith.cmpi sgt, %4, %c0_7 : index
    cf.assert %18, "canonical resource size must be positive"
    %c8 = arith.constant 8 : index
    %19 = arith.subi %4, %c1 : index
    %low, %high = arith.mului_extended %19, %c8 : index
    %c0_8 = arith.constant 0 : index
    %20 = arith.cmpi eq, %high, %c0_8 : index
    cf.assert %20, "queue member vectorized size must not overflow"
    %sum, %overflow = arith.addui_extended %low, %c1 : index, i1
    %false = arith.constant false
    %21 = arith.cmpi eq, %overflow, %false : i1
    cf.assert %21, "queue member vectorized size must not overflow"
    %c4 = arith.constant 4 : index
    %low_9, %high_10 = arith.mului_extended %sum, %c4 : index
    %c0_11 = arith.constant 0 : index
    %22 = arith.cmpi eq, %high_10, %c0_11 : index
    cf.assert %22, "queue member byte size must not overflow"
    %c0_12 = arith.constant 0 : index
    %23 = arith.cmpi sgt, %low_9, %c0_12 : index
    cf.assert %23, "resource size must be positive"
    %c32 = arith.constant 32 : index
    %24 = arith.ceildivsi %low_9, %c32 : index
    %low_13, %high_14 = arith.mulsi_extended %24, %c32 : index
    %c0_15 = arith.constant 0 : index
    %25 = arith.cmpi sge, %low_13, %c0_15 : index
    %26 = arith.cmpi eq, %high_14, %c0_15 : index
    %27 = arith.andi %25, %26 : i1
    cf.assert %27, "aligned resource size must not overflow"
    %c1_16 = arith.constant 1 : index
    %c0_17 = arith.constant 0 : index
    %28 = arith.cmpi sgt, %4, %c0_17 : index
    cf.assert %28, "canonical resource size must be positive"
    %29 = arith.subi %4, %c1_16 : index
    %true = arith.constant true
    cf.assert %true, "queue member vectorized size must not overflow"
    %sum_18, %overflow_19 = arith.addui_extended %29, %c1_16 : index, i1
    %false_20 = arith.constant false
    %30 = arith.cmpi eq, %overflow_19, %false_20 : i1
    cf.assert %30, "queue member vectorized size must not overflow"
    %c4_21 = arith.constant 4 : index
    %low_22, %high_23 = arith.mului_extended %sum_18, %c4_21 : index
    %c0_24 = arith.constant 0 : index
    %31 = arith.cmpi eq, %high_23, %c0_24 : index
    cf.assert %31, "queue member byte size must not overflow"
    %c0_25 = arith.constant 0 : index
    %32 = arith.cmpi sgt, %low_22, %c0_25 : index
    cf.assert %32, "resource size must be positive"
    %c32_26 = arith.constant 32 : index
    %33 = arith.ceildivsi %low_22, %c32_26 : index
    %low_27, %high_28 = arith.mulsi_extended %33, %c32_26 : index
    %c0_29 = arith.constant 0 : index
    %34 = arith.cmpi sge, %low_27, %c0_29 : index
    %35 = arith.cmpi eq, %high_28, %c0_29 : index
    %36 = arith.andi %34, %35 : i1
    cf.assert %36, "aligned resource size must not overflow"
    %c1_30 = arith.constant 1 : index
    %c0_31 = arith.constant 0 : index
    %37 = arith.cmpi sgt, %4, %c0_31 : index
    cf.assert %37, "canonical resource size must be positive"
    %38 = arith.subi %4, %c1_30 : index
    %true_32 = arith.constant true
    cf.assert %true_32, "queue member vectorized size must not overflow"
    %sum_33, %overflow_34 = arith.addui_extended %38, %c1_30 : index, i1
    %false_35 = arith.constant false
    %39 = arith.cmpi eq, %overflow_34, %false_35 : i1
    cf.assert %39, "queue member vectorized size must not overflow"
    %c4_36 = arith.constant 4 : index
    %low_37, %high_38 = arith.mului_extended %sum_33, %c4_36 : index
    %c0_39 = arith.constant 0 : index
    %40 = arith.cmpi eq, %high_38, %c0_39 : index
    cf.assert %40, "queue member byte size must not overflow"
    %c0_40 = arith.constant 0 : index
    %41 = arith.cmpi sgt, %low_37, %c0_40 : index
    cf.assert %41, "resource size must be positive"
    %c32_41 = arith.constant 32 : index
    %42 = arith.ceildivsi %low_37, %c32_41 : index
    %low_42, %high_43 = arith.mulsi_extended %42, %c32_41 : index
    %c0_44 = arith.constant 0 : index
    %43 = arith.cmpi sge, %low_42, %c0_44 : index
    %44 = arith.cmpi eq, %high_43, %c0_44 : index
    %45 = arith.andi %43, %44 : i1
    cf.assert %45, "aligned resource size must not overflow"
    %c1_45 = arith.constant 1 : index
    %c0_46 = arith.constant 0 : index
    %46 = arith.cmpi sgt, %4, %c0_46 : index
    cf.assert %46, "canonical resource size must be positive"
    %47 = arith.subi %4, %c1_45 : index
    %true_47 = arith.constant true
    cf.assert %true_47, "queue member vectorized size must not overflow"
    %sum_48, %overflow_49 = arith.addui_extended %47, %c1_45 : index, i1
    %false_50 = arith.constant false
    %48 = arith.cmpi eq, %overflow_49, %false_50 : i1
    cf.assert %48, "queue member vectorized size must not overflow"
    %c4_51 = arith.constant 4 : index
    %low_52, %high_53 = arith.mului_extended %sum_48, %c4_51 : index
    %c0_54 = arith.constant 0 : index
    %49 = arith.cmpi eq, %high_53, %c0_54 : index
    cf.assert %49, "queue member byte size must not overflow"
    %c0_55 = arith.constant 0 : index
    %50 = arith.cmpi sgt, %low_52, %c0_55 : index
    cf.assert %50, "resource size must be positive"
    %c32_56 = arith.constant 32 : index
    %51 = arith.ceildivsi %low_52, %c32_56 : index
    %low_57, %high_58 = arith.mulsi_extended %51, %c32_56 : index
    %c0_59 = arith.constant 0 : index
    %52 = arith.cmpi sge, %low_57, %c0_59 : index
    %53 = arith.cmpi eq, %high_58, %c0_59 : index
    %54 = arith.andi %52, %53 : i1
    cf.assert %54, "aligned resource size must not overflow"
    %c0_60 = arith.constant 0 : index
    %c1_61 = arith.constant 1 : index
    %55 = afir.symbolic_eval  {afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>, expr = #afir.expr<"39">} : () -> index
    %56 = afir.symbolic_eval  {afir.axis_binding = #afir.axis_binding<axis = 1, role = axis_size>, expr = #afir.expr<"3420">} : () -> index
    %57 = arith.remsi %56, %4 {afir.axis_binding = #afir.axis_binding<axis = 3, role = tail_size>} : index
    %58 = arith.divsi %56, %4 {afir.axis_binding = #afir.axis_binding<axis = 2, role = axis_size>} : index
    %59 = arith.cmpi ne, %57, %c0_60 : index
    %60 = arith.select %59, %c1_61, %c0_60 : index
    %61 = arith.addi %58, %60 {afir.axis_binding = #afir.axis_binding<axis = 2, role = loop_size>} : index
    %62 = arith.muli %55, %61 {afir.axis_binding = #afir.axis_binding<axis = 4, role = axis_size>} : index
    %63 = arith.remsi %62, %0 {afir.axis_binding = #afir.axis_binding<axis = 6, role = tail_size>} : index
    %64 = arith.divsi %62, %0 {afir.axis_binding = #afir.axis_binding<axis = 5, role = axis_size>} : index
    %65 = arith.cmpi ne, %63, %c0_60 : index
    %66 = arith.select %65, %c1_61, %c0_60 : index
    %67 = arith.addi %64, %66 {afir.axis_binding = #afir.axis_binding<axis = 5, role = loop_size>} : index
    %68 = afir.block_id {dimension = 0 : i64} : index
    %69 = arith.remsi %68, %67 {afir.axis_binding = #afir.axis_binding<axis = 5, role = axis_index>} : index
    %70 = arith.cmpi slt, %69, %64 : index
    %71 = arith.select %70, %0, %63 {afir.axis_binding = #afir.axis_binding<axis = 6, role = actual_size>} : index
    %72 = arith.muli %69, %0 : index
    scf.for %arg5 = %c0_60 to %71 step %c1_61 {
      %73 = arith.addi %72, %arg5 {afir.axis_binding = #afir.axis_binding<axis = 4, role = axis_index>} : index
      %74 = arith.divsi %73, %61 : index
      %75 = arith.remsi %74, %55 {afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_index>} : index
      %76 = arith.remsi %73, %61 {afir.axis_binding = #afir.axis_binding<axis = 2, role = axis_index>} : index
      %77 = arith.cmpi slt, %76, %58 : index
      %78 = arith.select %77, %4, %57 {afir.axis_binding = #afir.axis_binding<axis = 3, role = actual_size>} : index
      %79 = ascendc.que_bind.alloc_tensor %6 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %80 = ascendc.reinterpret_cast %79 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<1x?x?xi32>
      %c0_62 = arith.constant 0 : index
      %81 = arith.cmpi uge, %low_13, %c0_62 : index
      cf.assert %81, "resource member offset must not overflow"
      %82 = afir.load %16 outs(%80) {afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"8">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<role = <input>>], afir.result_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"8">],role = <compute>>], afir.sched = #afir.sched<axis = [5, 6, 3], loop_axis = 6>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"(3420 / (a1t_size))">, #afir.expr<"a1t_size">], indexing_maps = [#map, #map1]} : !ascendc.global_tensor<*xi32>, !ascendc.local_tensor<1x?x?xi32> -> !ascendc.local_tensor<1x?x?xi32>
      %83 = ascendc.que_bind.alloc_tensor %12 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %84 = ascendc.reinterpret_cast %83 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 1, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<1x?x?xi32>
      %c0_63 = arith.constant 0 : index
      %85 = arith.cmpi uge, %low_42, %c0_63 : index
      cf.assert %85, "resource member offset must not overflow"
      ascendc.pipe_barrier pipe_mte2
      ascendc.que_bind.enque_tensor %6, %79 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %86 = ascendc.que_bind.deque_tensor %6 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %87 = ascendc.reinterpret_cast %86 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<1x?x?xi32>
      %88 = afir.remove_pad %87 outs(%84) {afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"8">],role = <compute>>], afir.result_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.sched = #afir.sched<axis = [5, 6, 3], loop_axis = 6>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"(3420 / (a1t_size))">, #afir.expr<"a1t_size">]} : !ascendc.local_tensor<1x?x?xi32>, !ascendc.local_tensor<1x?x?xi32> -> !ascendc.local_tensor<1x?x?xi32>
      ascendc.pipe_barrier pipe_v
      ascendc.que_bind.free_tensor %6, %86 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %89 = ascendc.que_bind.alloc_tensor %9 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %90 = ascendc.reinterpret_cast %89 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<39x?x?xi32>
      %c0_64 = arith.constant 0 : index
      %91 = arith.cmpi uge, %low_27, %c0_64 : index
      cf.assert %91, "resource member offset must not overflow"
      %92 = afir.load %15 outs(%90) {afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<role = <input>>], afir.result_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.sched = #afir.sched<axis = [5, 6, 3], loop_axis = 6>, afir.symbolic_shape = [#afir.expr<"39">, #afir.expr<"(3420 / (a1t_size))">, #afir.expr<"a1t_size">], indexing_maps = [#map, #map1]} : !ascendc.global_tensor<*xi32>, !ascendc.local_tensor<39x?x?xi32> -> !ascendc.local_tensor<39x?x?xi32>
      %93 = ascendc.reinterpret_cast %83 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<39x?x?xi32>
      %c0_65 = arith.constant 0 : index
      %94 = arith.cmpi uge, %low_57, %c0_65 : index
      cf.assert %94, "resource member offset must not overflow"
      afir.pipe_barrier vector
      ascendc.pipe_barrier pipe_mte2
      ascendc.que_bind.enque_tensor %9, %89 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %95 = ascendc.que_bind.deque_tensor %9 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %96 = ascendc.reinterpret_cast %95 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<39x?x?xi32>
      %97 = afir.maximum %84, %96 outs(%93) {afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"1">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"0">, <"(2 * a1t_size)">, <"2">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>, #afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.result_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.sched = #afir.sched<axis = [5, 6, 3], loop_axis = 6>, afir.symbolic_shape = [#afir.expr<"39">, #afir.expr<"(3420 / (a1t_size))">, #afir.expr<"a1t_size">]} : (!ascendc.local_tensor<1x?x?xi32>, !ascendc.local_tensor<39x?x?xi32>), !ascendc.local_tensor<39x?x?xi32> -> !ascendc.local_tensor<39x?x?xi32>
      ascendc.pipe_barrier pipe_v
      ascendc.que_bind.free_tensor %9, %95 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      ascendc.que_bind.enque_tensor %12, %83 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %98 = ascendc.que_bind.deque_tensor %12 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %99 = ascendc.reinterpret_cast %98 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<39x?x?xi32>
      afir.store %99 outs(%17) {afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <output>>], afir.operand_descs = [#afir.tensor_desc<axis = [0, 2, 3],repeats = [<"39">, <"(3420 / (a1t_size))">, <"a1t_size">],strides = [<"3420">, <"a1t_size">, <"1">],vectorized_axis = [3],vectorized_strides = [<"1">],role = <compute>>], afir.sched = #afir.sched<axis = [5, 6, 3], loop_axis = 6>, afir.symbolic_shape = [#afir.expr<"39">, #afir.expr<"(3420 / (a1t_size))">, #afir.expr<"a1t_size">], indexing_maps = [#map1, #map]} : !ascendc.local_tensor<39x?x?xi32>, !ascendc.global_tensor<*xi32>
      ascendc.pipe_barrier pipe_mte3
      ascendc.pipe_barrier pipe_v
      ascendc.que_bind.free_tensor %12, %98 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
    } {afir.axis_binding = #afir.axis_binding<axis = 6, role = loop>}
    return
  }
  func.func private @stage0_template1(%arg0: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>}, %arg1: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>}, %arg2: memref<i32, 22 : i32> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>}, %arg3: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>}, %arg4: !emitasc.py_struct<"TilingData", [i64, i64, i64, i64, i64, i64, i64], ["block_dim", "a0t_size", "a0Tb_size", "q1_size", "q2_size", "b0_size", "b1_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {afir.arg_descs = [#afir.tensor_desc<role = <input>>, #afir.tensor_desc<role = <input>>, #afir.tensor_desc<role = <output>>], afir.asc_graph = #afir.asc_graph<tiling_key = 1,axes = [<id = 0, name = "a0", axis_type = Original, size = <"39">, align = <"1">, split_pair_other_id = 0>, <id = 1, name = "a1", axis_type = Original, size = <"3420">, align = <"1">, split_pair_other_id = 0>, <id = 2, name = "a0T", axis_type = TileOuter, size = <"Ceiling((39 / (a0t_size)))">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0TB", axis_type = BlockOuter, size = <"Ceiling((Ceiling((39 / (a0t_size))) / (a0Tb_size)))">, align = <"1">, from = [2], split_pair_other_id = 5>, <id = 5, name = "a0Tb", axis_type = BlockInner, size = <"a0Tb_size">, align = <"1">, from = [2], split_pair_other_id = 4>], type = Compute, size_var = [<"a0t_size">, <"a0Tb_size">]>, afir.axis_bindings = [#afir.axis_binding<axis = 0, role = axis_size>, #afir.axis_binding<axis = 1, role = axis_size>, #afir.axis_binding<axis = 2, role = axis_index>, #afir.axis_binding<axis = 2, role = axis_size>, #afir.axis_binding<axis = 2, role = loop_size>, #afir.axis_binding<axis = 3, role = axis_size>, #afir.axis_binding<axis = 3, role = tail_size>, #afir.axis_binding<axis = 3, role = actual_size>, #afir.axis_binding<axis = 4, role = axis_index>, #afir.axis_binding<axis = 4, role = axis_size>, #afir.axis_binding<axis = 4, role = loop_size>, #afir.axis_binding<axis = 5, role = loop>, #afir.axis_binding<axis = 5, role = axis_size>, #afir.axis_binding<axis = 5, role = tail_size>, #afir.axis_binding<axis = 5, role = actual_size>], afir.buffer_ids = array<i64: 0, 1>, afir.double_buffer = false, afir.function_role = #afir.function_role<kernel_body>, afir.original_graph_name = "graph_hint_0_B0Y0_inline_S0G0C2", afir.queue_ids = array<i64: 1, 2>, afir.workspace_size = #afir.expr<"0">, afplan.variant = #afplan.variant<stage = 0, template = 1>, ascendc.aicore, ascendc.num_inputs = 3 : i32} {
    %0 = afir.tiling_param "b1_size" : index
    %1 = afir.tiling_param "b0_size" : index
    %2 = afir.tiling_param "q1_size" : index
    %3 = afir.tiling_param "q2_size" : index
    %4 = afir.tiling_param "a0t_size" {afir.axis_binding = #afir.axis_binding<axis = 3, role = axis_size>} : index
    %5 = afir.tiling_param "a0Tb_size" {afir.axis_binding = #afir.axis_binding<axis = 5, role = axis_size>} : index
    %6 = ascendc.pipe
    %7 = ascendc.queue : <vecin, 2>
    %c0 = arith.constant 0 : index
    %8 = arith.cmpi sgt, %2, %c0 : index
    cf.assert %8, "canonical resource size must be positive"
    %c0_0 = arith.constant 0 : index
    %9 = arith.cmpi sgt, %2, %c0_0 : index
    cf.assert %9, "resource size must be positive"
    %c2_i32 = arith.constant 2 : i32
    ascendc.pipe.init_queue %6, %7, %c2_i32, %2 : !ascendc.queue<vecin, 2>, i32, index
    %10 = ascendc.queue : <vecout, 2>
    %c0_1 = arith.constant 0 : index
    %11 = arith.cmpi sgt, %3, %c0_1 : index
    cf.assert %11, "canonical resource size must be positive"
    %c0_2 = arith.constant 0 : index
    %12 = arith.cmpi sgt, %3, %c0_2 : index
    cf.assert %12, "resource size must be positive"
    %c2_i32_3 = arith.constant 2 : i32
    ascendc.pipe.init_queue %6, %10, %c2_i32_3, %3 : !ascendc.queue<vecout, 2>, i32, index
    %13 = ascendc.tbuf : <veccalc>
    %c0_4 = arith.constant 0 : index
    %14 = arith.cmpi sgt, %1, %c0_4 : index
    cf.assert %14, "canonical resource size must be positive"
    %c0_5 = arith.constant 0 : index
    %15 = arith.cmpi sgt, %1, %c0_5 : index
    cf.assert %15, "resource size must be positive"
    ascendc.pipe.init_buffer %6, %13, %1 : !ascendc.tbuf<veccalc>, index
    %16 = ascendc.tbuf : <veccalc>
    %c0_6 = arith.constant 0 : index
    %17 = arith.cmpi sgt, %0, %c0_6 : index
    cf.assert %17, "canonical resource size must be positive"
    %c0_7 = arith.constant 0 : index
    %18 = arith.cmpi sgt, %0, %c0_7 : index
    cf.assert %18, "resource size must be positive"
    ascendc.pipe.init_buffer %6, %16, %0 : !ascendc.tbuf<veccalc>, index
    %19 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %19, %arg0 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %20 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %20, %arg1 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %21 = ascendc.global_tensor {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>} : !ascendc.global_tensor<*xi32>
    ascendc.global_tensor.set_global_buffer %21, %arg2 : !ascendc.global_tensor<*xi32>, memref<i32, 22 : i32>
    %22 = ascendc.tbuf.get_tensor %13 : !ascendc.tbuf<veccalc>, !ascendc.local_tensor<?xui8>
    %23 = ascendc.tbuf.get_tensor %16 : !ascendc.tbuf<veccalc>, !ascendc.local_tensor<?xui8>
    %c1 = arith.constant 1 : index
    %c0_8 = arith.constant 0 : index
    %24 = arith.cmpi sgt, %4, %c0_8 : index
    cf.assert %24, "canonical resource size must be positive"
    %c3424 = arith.constant 3424 : index
    %25 = arith.subi %4, %c1 : index
    %low, %high = arith.mului_extended %25, %c3424 : index
    %c0_9 = arith.constant 0 : index
    %26 = arith.cmpi eq, %high, %c0_9 : index
    cf.assert %26, "queue member vectorized size must not overflow"
    %c3419 = arith.constant 3419 : index
    %true = arith.constant true
    cf.assert %true, "queue member vectorized size must not overflow"
    %sum, %overflow = arith.addui_extended %low, %c3419 : index, i1
    %false = arith.constant false
    %27 = arith.cmpi eq, %overflow, %false : i1
    cf.assert %27, "queue member vectorized size must not overflow"
    %sum_10, %overflow_11 = arith.addui_extended %sum, %c1 : index, i1
    %false_12 = arith.constant false
    %28 = arith.cmpi eq, %overflow_11, %false_12 : i1
    cf.assert %28, "queue member vectorized size must not overflow"
    %c4 = arith.constant 4 : index
    %low_13, %high_14 = arith.mului_extended %sum_10, %c4 : index
    %c0_15 = arith.constant 0 : index
    %29 = arith.cmpi eq, %high_14, %c0_15 : index
    cf.assert %29, "queue member byte size must not overflow"
    %c0_16 = arith.constant 0 : index
    %30 = arith.cmpi sgt, %low_13, %c0_16 : index
    cf.assert %30, "resource size must be positive"
    %c32 = arith.constant 32 : index
    %31 = arith.ceildivsi %low_13, %c32 : index
    %low_17, %high_18 = arith.mulsi_extended %31, %c32 : index
    %c0_19 = arith.constant 0 : index
    %32 = arith.cmpi sge, %low_17, %c0_19 : index
    %33 = arith.cmpi eq, %high_18, %c0_19 : index
    %34 = arith.andi %32, %33 : i1
    cf.assert %34, "aligned resource size must not overflow"
    %c1_20 = arith.constant 1 : index
    %c0_21 = arith.constant 0 : index
    %35 = arith.cmpi sgt, %4, %c0_21 : index
    cf.assert %35, "canonical resource size must be positive"
    %c3424_22 = arith.constant 3424 : index
    %36 = arith.subi %4, %c1_20 : index
    %low_23, %high_24 = arith.mului_extended %36, %c3424_22 : index
    %c0_25 = arith.constant 0 : index
    %37 = arith.cmpi eq, %high_24, %c0_25 : index
    cf.assert %37, "queue member vectorized size must not overflow"
    %c3419_26 = arith.constant 3419 : index
    %true_27 = arith.constant true
    cf.assert %true_27, "queue member vectorized size must not overflow"
    %sum_28, %overflow_29 = arith.addui_extended %low_23, %c3419_26 : index, i1
    %false_30 = arith.constant false
    %38 = arith.cmpi eq, %overflow_29, %false_30 : i1
    cf.assert %38, "queue member vectorized size must not overflow"
    %sum_31, %overflow_32 = arith.addui_extended %sum_28, %c1_20 : index, i1
    %false_33 = arith.constant false
    %39 = arith.cmpi eq, %overflow_32, %false_33 : i1
    cf.assert %39, "queue member vectorized size must not overflow"
    %c4_34 = arith.constant 4 : index
    %low_35, %high_36 = arith.mului_extended %sum_31, %c4_34 : index
    %c0_37 = arith.constant 0 : index
    %40 = arith.cmpi eq, %high_36, %c0_37 : index
    cf.assert %40, "queue member byte size must not overflow"
    %c0_38 = arith.constant 0 : index
    %41 = arith.cmpi sgt, %low_35, %c0_38 : index
    cf.assert %41, "resource size must be positive"
    %c32_39 = arith.constant 32 : index
    %42 = arith.ceildivsi %low_35, %c32_39 : index
    %low_40, %high_41 = arith.mulsi_extended %42, %c32_39 : index
    %c0_42 = arith.constant 0 : index
    %43 = arith.cmpi sge, %low_40, %c0_42 : index
    %44 = arith.cmpi eq, %high_41, %c0_42 : index
    %45 = arith.andi %43, %44 : i1
    cf.assert %45, "aligned resource size must not overflow"
    %46 = ascendc.reinterpret_cast %23 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<1x1x1x3420xi32>
    %47 = ascendc.reinterpret_cast %22 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<1x1x1x3420xi32>
    %c0_43 = arith.constant 0 : index
    %c1_44 = arith.constant 1 : index
    %48 = afir.symbolic_eval  {afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>, expr = #afir.expr<"39">} : () -> index
    %49 = afir.symbolic_eval  {afir.axis_binding = #afir.axis_binding<axis = 1, role = axis_size>, expr = #afir.expr<"3420">} : () -> index
    %50 = arith.remsi %48, %4 {afir.axis_binding = #afir.axis_binding<axis = 3, role = tail_size>} : index
    %51 = arith.divsi %48, %4 {afir.axis_binding = #afir.axis_binding<axis = 2, role = axis_size>} : index
    %52 = arith.cmpi ne, %50, %c0_43 : index
    %53 = arith.select %52, %c1_44, %c0_43 : index
    %54 = arith.addi %51, %53 {afir.axis_binding = #afir.axis_binding<axis = 2, role = loop_size>} : index
    %55 = arith.remsi %54, %5 {afir.axis_binding = #afir.axis_binding<axis = 5, role = tail_size>} : index
    %56 = arith.divsi %54, %5 {afir.axis_binding = #afir.axis_binding<axis = 4, role = axis_size>} : index
    %57 = arith.cmpi ne, %55, %c0_43 : index
    %58 = arith.select %57, %c1_44, %c0_43 : index
    %59 = arith.addi %56, %58 {afir.axis_binding = #afir.axis_binding<axis = 4, role = loop_size>} : index
    %60 = afir.block_id {dimension = 0 : i64} : index
    %61 = arith.remsi %60, %59 {afir.axis_binding = #afir.axis_binding<axis = 4, role = axis_index>} : index
    %62 = afir.load %19 outs(%46) {afir.destination_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"8">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<role = <input>>], afir.result_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"8">],role = <compute>>], afir.sched = #afir.sched<axis = [4, 5, 3, 1], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"3420">], indexing_maps = [#map2, #map3]} : !ascendc.global_tensor<*xi32>, !ascendc.local_tensor<1x1x1x3420xi32> -> !ascendc.local_tensor<1x1x1x3420xi32>
    %63 = afir.event_record : <from = transfer_in, to = vector>
    afir.event_wait %63 : <from = transfer_in, to = vector>
    %64 = arith.cmpi slt, %61, %56 : index
    %65 = arith.select %64, %5, %55 {afir.axis_binding = #afir.axis_binding<axis = 5, role = actual_size>} : index
    %66 = arith.muli %61, %5 : index
    scf.for %arg5 = %c0_43 to %65 step %c1_44 {
      %c0_45 = arith.constant 0 : index
      %67 = arith.cmpi eq, %arg5, %c0_45 : index
      %68 = arith.muli %61, %5 : index
      %69 = arith.addi %68, %arg5 : index
      %70 = arith.remsi %69, %54 : index
      %71 = arith.cmpi eq, %70, %c0_45 : index
      %72 = arith.ori %67, %71 : i1
      %73 = arith.addi %66, %arg5 {afir.axis_binding = #afir.axis_binding<axis = 2, role = axis_index>} : index
      %74 = arith.cmpi slt, %73, %51 : index
      %75 = arith.select %74, %4, %50 {afir.axis_binding = #afir.axis_binding<axis = 3, role = actual_size>} : index
      scf.if %72 {
        %88 = afir.remove_pad %46 outs(%47) {afir.destination_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"8">],role = <compute>>], afir.result_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"1">],role = <compute>>], afir.sched = #afir.sched<axis = [4, 5, 3, 1], loop_axis = 5, exec_condition = cache_block_split_fused_brc_axis>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"3420">]} : !ascendc.local_tensor<1x1x1x3420xi32>, !ascendc.local_tensor<1x1x1x3420xi32> -> !ascendc.local_tensor<1x1x1x3420xi32>
      }
      %76 = ascendc.que_bind.alloc_tensor %7 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %77 = ascendc.reinterpret_cast %76 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<?x?x?x3420xi32>
      %c0_46 = arith.constant 0 : index
      %78 = arith.cmpi uge, %low_17, %c0_46 : index
      cf.assert %78, "resource member offset must not overflow"
      %79 = afir.load %20 outs(%77) {afir.destination_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<role = <input>>], afir.result_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.sched = #afir.sched<axis = [4, 5, 3, 1], loop_axis = 5>, afir.symbolic_shape = [#afir.expr<"(39 / (a0Tb_size * a0t_size))">, #afir.expr<"a0Tb_size">, #afir.expr<"a0t_size">, #afir.expr<"3420">], indexing_maps = [#map2, #map3]} : !ascendc.global_tensor<*xi32>, !ascendc.local_tensor<?x?x?x3420xi32> -> !ascendc.local_tensor<?x?x?x3420xi32>
      %80 = ascendc.que_bind.alloc_tensor %10 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %81 = ascendc.reinterpret_cast %80 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<?x?x?x3420xi32>
      %c0_47 = arith.constant 0 : index
      %82 = arith.cmpi uge, %low_40, %c0_47 : index
      cf.assert %82, "resource member offset must not overflow"
      afir.pipe_barrier vector
      ascendc.pipe_barrier pipe_mte2
      ascendc.que_bind.enque_tensor %7, %76 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %83 = ascendc.que_bind.deque_tensor %7 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      %84 = ascendc.reinterpret_cast %83 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<?x?x?x3420xi32>
      %85 = afir.maximum %47, %84 outs(%81) {afir.destination_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.operand_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"1">, <"1">, <"1">, <"3420">],strides = [<"0">, <"0">, <"0">, <"2">],vectorized_axis = [3, 1],vectorized_strides = [<"0">, <"1">],role = <compute>>, #afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.result_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.sched = #afir.sched<axis = [4, 5, 3, 1], loop_axis = 5>, afir.symbolic_shape = [#afir.expr<"(39 / (a0Tb_size * a0t_size))">, #afir.expr<"a0Tb_size">, #afir.expr<"a0t_size">, #afir.expr<"3420">]} : (!ascendc.local_tensor<1x1x1x3420xi32>, !ascendc.local_tensor<?x?x?x3420xi32>), !ascendc.local_tensor<?x?x?x3420xi32> -> !ascendc.local_tensor<?x?x?x3420xi32>
      ascendc.pipe_barrier pipe_v
      ascendc.que_bind.free_tensor %7, %83 : !ascendc.queue<vecin, 2>, !ascendc.local_tensor<?xui8>
      ascendc.que_bind.enque_tensor %10, %80 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %86 = ascendc.que_bind.deque_tensor %10 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
      %87 = ascendc.reinterpret_cast %86 {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : !ascendc.local_tensor<?xui8> to !ascendc.local_tensor<?x?x?x3420xi32>
      afir.store %87 outs(%21) {afir.destination_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <output>>], afir.operand_descs = [#afir.tensor_desc<axis = [4, 5, 3, 1],repeats = [<"(39 / (a0Tb_size * a0t_size))">, <"a0Tb_size">, <"a0t_size">, <"3420">],strides = [<"(3420 * a0Tb_size * a0t_size)">, <"(3420 * a0t_size)">, <"3420">, <"1">],vectorized_axis = [3, 1],vectorized_strides = [<"3424">, <"1">],role = <compute>>], afir.sched = #afir.sched<axis = [4, 5, 3, 1], loop_axis = 5>, afir.symbolic_shape = [#afir.expr<"(39 / (a0Tb_size * a0t_size))">, #afir.expr<"a0Tb_size">, #afir.expr<"a0t_size">, #afir.expr<"3420">], indexing_maps = [#map3, #map2]} : !ascendc.local_tensor<?x?x?x3420xi32>, !ascendc.global_tensor<*xi32>
      ascendc.pipe_barrier pipe_mte3
      ascendc.que_bind.free_tensor %10, %86 : !ascendc.queue<vecout, 2>, !ascendc.local_tensor<?xui8>
    } {afir.axis_binding = #afir.axis_binding<axis = 5, role = loop>}
    return
  }
}



// SELECT-LABEL: func.func private @stage0_template0
// SELECT: id = "maximum.tensor_tensor
// SELECT-LABEL: func.func private @stage0_template1
// SELECT: maximum.row_broadcast_inline
// LOWER-LABEL: func.func private @stage0_template0
// LOWER: ascendc.max_l2
// LOWER-LABEL: func.func private @stage0_template1
// LOWER: ascendc.binary_brc_inline
// 注：stage0_template1 的条件写 CHECK 记录的是这条形态的既有行为（!3404 前后一致），
// 不能当作本 PR 新判据的端到端证据；新判据由 BinaryElementwiseL2CapabilityTest 里
// 直接调用 isSourceViewRewrittenEachIteration 的单测覆盖。
