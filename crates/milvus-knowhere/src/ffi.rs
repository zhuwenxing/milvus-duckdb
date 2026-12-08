//! Raw C ABI bindings for `zilliztech/knowhere` (`include/knowhere/c_api.h`, ABI 1).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub type knowhere_index_handle = u64;
pub type knowhere_binary_set_handle = u64;

pub const KNOWHERE_FP32: i32 = 1;
pub const KNOWHERE_BIN1: i32 = 2;
pub const KNOWHERE_FP16: i32 = 3;
pub const KNOWHERE_BF16: i32 = 4;
pub const KNOWHERE_INT8: i32 = 5;

pub const KNOWHERE_SUCCESS: i32 = 0;
pub const KNOWHERE_INVALID_ARGUMENT: i32 = 1;
pub const KNOWHERE_CLOSED: i32 = 2;
pub const KNOWHERE_UNSUPPORTED: i32 = 3;
pub const KNOWHERE_ERROR: i32 = 4;
pub const KNOWHERE_OUT_OF_MEMORY: i32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct knowhere_vectors {
    pub data: *const c_void,
    pub bytes: u64,
    pub rows: i64,
    pub dimensions: i64,
    pub dtype: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct knowhere_bitset {
    pub data: *const u8,
    pub bytes: u64,
    pub bits: i64,
}

#[repr(C)]
#[derive(Debug)]
pub struct knowhere_search_result {
    pub ids: *mut i64,
    pub ids_bytes: u64,
    pub distances: *mut f32,
    pub distances_bytes: u64,
    pub top_k: i64,
}

unsafe extern "C" {
    pub fn knowhere_last_error() -> *const c_char;
    pub fn knowhere_c_abi_version() -> i32;
    pub fn knowhere_index_version_minimum() -> i32;
    pub fn knowhere_index_version_current() -> i32;
    pub fn knowhere_index_version_maximum() -> i32;

    pub fn knowhere_search_thread_pool_resize(threads: i64) -> i32;
    pub fn knowhere_search_thread_pool_size(output: *mut i64) -> i32;
    pub fn knowhere_build_thread_pool_resize(threads: i64) -> i32;
    pub fn knowhere_build_thread_pool_size(output: *mut i64) -> i32;

    pub fn knowhere_index_create(
        index_type: *const c_char,
        dtype: i32,
        version: i32,
        output: *mut knowhere_index_handle,
    ) -> i32;
    pub fn knowhere_index_destroy(handle: knowhere_index_handle) -> i32;

    pub fn knowhere_index_build(
        handle: knowhere_index_handle,
        vectors: *const knowhere_vectors,
        parameters: *const c_char,
    ) -> i32;

    pub fn knowhere_index_search(
        handle: knowhere_index_handle,
        queries: *const knowhere_vectors,
        excluded: *const knowhere_bitset,
        result: *mut knowhere_search_result,
        parameters: *const c_char,
    ) -> i32;

    pub fn knowhere_index_info(
        handle: knowhere_index_handle,
        rows: *mut i64,
        dimensions: *mut i64,
    ) -> i32;

    pub fn knowhere_index_serialize(
        handle: knowhere_index_handle,
        output: *mut knowhere_binary_set_handle,
    ) -> i32;

    pub fn knowhere_index_deserialize(
        handle: knowhere_index_handle,
        data: knowhere_binary_set_handle,
        parameters: *const c_char,
    ) -> i32;

    pub fn knowhere_bruteforce(
        base: *const knowhere_vectors,
        queries: *const knowhere_vectors,
        excluded: *const knowhere_bitset,
        result: *mut knowhere_search_result,
        parameters: *const c_char,
    ) -> i32;

    pub fn knowhere_binary_set_create(output: *mut knowhere_binary_set_handle) -> i32;
    pub fn knowhere_binary_set_destroy(handle: knowhere_binary_set_handle) -> i32;
    pub fn knowhere_binary_set_count(
        handle: knowhere_binary_set_handle,
        output: *mut u64,
    ) -> i32;
    pub fn knowhere_binary_set_name(
        handle: knowhere_binary_set_handle,
        index: u64,
        output: *mut c_char,
        capacity: u64,
        required: *mut u64,
    ) -> i32;
    pub fn knowhere_binary_set_length(
        handle: knowhere_binary_set_handle,
        name: *const c_char,
        output: *mut u64,
    ) -> i32;
    pub fn knowhere_binary_set_allocate(
        handle: knowhere_binary_set_handle,
        name: *const c_char,
        length: u64,
    ) -> i32;
    pub fn knowhere_binary_set_write(
        handle: knowhere_binary_set_handle,
        name: *const c_char,
        offset: u64,
        data: *const c_void,
        length: u64,
    ) -> i32;
    pub fn knowhere_binary_set_read(
        handle: knowhere_binary_set_handle,
        name: *const c_char,
        offset: u64,
        data: *mut c_void,
        length: u64,
    ) -> i32;
}
