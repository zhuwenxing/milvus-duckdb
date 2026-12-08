//! Complete Milvus 3.0 schema model, physical-to-logical `field_id` column mapping,
//! and Arrow 58 logical decoding for every Milvus data type.
//!
//! Aligns with Milvus 3.0 `internal/storage/arrow_util.go`:
//! - Physical column names in StorageV3 manifests & Vortex/Parquet files are
//!   stringified `field_id` (`"0"` = `__row_id`, `"1"` = `__timestamp`, `"100"` = PK, ...)
//!   or `external_field` or logical `name`.
//! - Dense vectors (`FloatVector`, `Int8Vector`) stored as `FixedSizeBinary` /
//!   `Binary` / `FixedSizeList<u8>` are decoded into Arrow `FixedSizeList<Float32/Int8, dim>`.
//! - `SparseFloatVector` binary `(u32 LE, f32 LE)` pairs are decoded into Arrow
//!   `Struct { indices: List<UInt32>, values: List<Float32> }`.
//! - `Timestamptz` stored as `Int64` UTC microseconds is decoded into Arrow
//!   `Timestamp(Microsecond, Some("UTC"))`.
//! - `JSON` / `$meta` dynamic fields stored as `Binary` or `Utf8` are decoded into `Utf8`.
//! - `Text` fields stored as Milvus LOB references are decoded via [`crate::lob::decode_lob_column`].
//! - Missing columns during schema evolution materialize declared `default_value` or NULL.

use std::sync::Arc;

use arrow_array::builder::{
    Float32Builder, ListBuilder, StringBuilder, StructBuilder, UInt32Builder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt8Type};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, StringArray, TimestampMicrosecondArray,
    new_null_array,
};
use arrow::buffer::Buffer;
use arrow_schema::{DataType, Field, Fields, TimeUnit};
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::io::StorageClient;
use crate::lob::decode_lob_column;

/// System field IDs reserved by Milvus.
pub const ROW_ID_FIELD_ID: i64 = 0;
pub const TIMESTAMP_FIELD_ID: i64 = 1;

/// Full Milvus 3.0 `schemapb.DataType` set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MilvusDataType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    Float,
    Double,
    String,
    VarChar,
    Text,
    Json,
    Timestamptz,
    Geometry,
    Array,
    Struct,
    BinaryVector,
    FloatVector,
    Float16Vector,
    BFloat16Vector,
    Int8Vector,
    SparseFloatVector,
    ArrayOfVector,
}

impl MilvusDataType {
    /// Parse from Milvus protojson enum string or numeric enum value.
    pub fn from_proto(raw: &ProtoDataType) -> Result<Self> {
        match raw {
            ProtoDataType::Int(n) => match n {
                1 => Ok(Self::Bool),
                2 => Ok(Self::Int8),
                3 => Ok(Self::Int16),
                4 => Ok(Self::Int32),
                5 => Ok(Self::Int64),
                10 => Ok(Self::Float),
                11 => Ok(Self::Double),
                20 => Ok(Self::String),
                21 => Ok(Self::VarChar),
                22 => Ok(Self::Array),
                23 => Ok(Self::Json),
                24 => Ok(Self::Geometry),
                25 => Ok(Self::Text),
                26 => Ok(Self::Timestamptz),
                27 => Ok(Self::Struct),
                100 => Ok(Self::BinaryVector),
                101 => Ok(Self::FloatVector),
                102 => Ok(Self::Float16Vector),
                103 => Ok(Self::BFloat16Vector),
                104 => Ok(Self::SparseFloatVector),
                105 => Ok(Self::Int8Vector),
                106 => Ok(Self::ArrayOfVector),
                other => Err(Error::Manifest(format!(
                    "unknown Milvus numeric DataType {other}"
                ))),
            },
            ProtoDataType::Str(s) => match s.as_str() {
                "Bool" => Ok(Self::Bool),
                "Int8" => Ok(Self::Int8),
                "Int16" => Ok(Self::Int16),
                "Int32" => Ok(Self::Int32),
                "Int64" => Ok(Self::Int64),
                "Float" => Ok(Self::Float),
                "Double" => Ok(Self::Double),
                "String" => Ok(Self::String),
                "VarChar" => Ok(Self::VarChar),
                "Text" => Ok(Self::Text),
                "JSON" | "Json" => Ok(Self::Json),
                "Timestamptz" => Ok(Self::Timestamptz),
                "Geometry" => Ok(Self::Geometry),
                "Array" => Ok(Self::Array),
                "Struct" => Ok(Self::Struct),
                "BinaryVector" => Ok(Self::BinaryVector),
                "FloatVector" => Ok(Self::FloatVector),
                "Float16Vector" => Ok(Self::Float16Vector),
                "BFloat16Vector" => Ok(Self::BFloat16Vector),
                "Int8Vector" => Ok(Self::Int8Vector),
                "SparseFloatVector" => Ok(Self::SparseFloatVector),
                "ArrayOfVector" => Ok(Self::ArrayOfVector),
                other => Err(Error::Manifest(format!(
                    "unknown Milvus DataType name {other:?}"
                ))),
            },
        }
    }
}

/// Default scalar value carried by a Milvus `FieldSchema` for schema evolution.
#[derive(Debug, Clone, PartialEq)]
pub enum MilvusDefaultValue {
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    String(String),
    Bytes(Vec<u8>),
    Timestamptz(i64),
}

/// Logical field definition from a Milvus 3.0 `CollectionSchema`.
#[derive(Debug, Clone)]
pub struct MilvusField {
    pub field_id: i64,
    pub name: String,
    pub data_type: MilvusDataType,
    pub is_primary_key: bool,
    pub is_dynamic: bool,
    pub nullable: bool,
    pub dim: Option<usize>,
    pub element_type: Option<MilvusDataType>,
    pub external_field: Option<String>,
    pub default_value: Option<MilvusDefaultValue>,
    /// Optional Milvus 3.0 `analyzer_params` JSON persisted in `type_params`.
    pub analyzer_params: Option<String>,
}

impl MilvusField {
    /// Candidate physical column names inside StorageV3 Vortex/Parquet files,
    /// checked in Milvus 3.0 priority order.
    pub fn physical_candidates(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(3);
        if let Some(ext) = &self.external_field
            && !ext.is_empty()
        {
            out.push(ext.clone());
        }
        out.push(self.field_id.to_string());
        if !out.iter().any(|c| c == &self.name) {
            out.push(self.name.clone());
        }
        out
    }

    /// Target Arrow 58 logical [`DataType`] exposed to DuckDB 2.0 `ArrowImporter`.
    pub fn arrow_data_type(&self) -> Result<DataType> {
        Ok(match self.data_type {
            MilvusDataType::Bool => DataType::Boolean,
            MilvusDataType::Int8 => DataType::Int8,
            MilvusDataType::Int16 => DataType::Int16,
            MilvusDataType::Int32 => DataType::Int32,
            MilvusDataType::Int64 => DataType::Int64,
            MilvusDataType::Float => DataType::Float32,
            MilvusDataType::Double => DataType::Float64,
            MilvusDataType::String
            | MilvusDataType::VarChar
            | MilvusDataType::Text
            | MilvusDataType::Json => DataType::Utf8,
            MilvusDataType::Timestamptz => {
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")))
            }
            MilvusDataType::BinaryVector
            | MilvusDataType::Float16Vector
            | MilvusDataType::BFloat16Vector
            | MilvusDataType::Geometry => DataType::Binary,
            MilvusDataType::FloatVector => {
                let dim = self.dim.ok_or_else(|| {
                    Error::Manifest(format!("FloatVector field {:?} missing dim", self.name))
                })?;
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    dim as i32,
                )
            }
            MilvusDataType::Int8Vector => {
                let dim = self.dim.ok_or_else(|| {
                    Error::Manifest(format!("Int8Vector field {:?} missing dim", self.name))
                })?;
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Int8, false)),
                    dim as i32,
                )
            }
            MilvusDataType::SparseFloatVector => sparse_vector_arrow_type(),
            MilvusDataType::Array => {
                let elem_dt = match self.element_type {
                    Some(MilvusDataType::Bool) => DataType::Boolean,
                    Some(MilvusDataType::Int8) => DataType::Int8,
                    Some(MilvusDataType::Int16) => DataType::Int16,
                    Some(MilvusDataType::Int32) => DataType::Int32,
                    Some(MilvusDataType::Int64) => DataType::Int64,
                    Some(MilvusDataType::Float) => DataType::Float32,
                    Some(MilvusDataType::Double) => DataType::Float64,
                    Some(MilvusDataType::String | MilvusDataType::VarChar) => DataType::Utf8,
                    _ => DataType::Binary,
                };
                DataType::List(Arc::new(Field::new("item", elem_dt, true)))
            }
            MilvusDataType::Struct | MilvusDataType::ArrayOfVector => DataType::Binary,
        })
    }

    pub fn arrow_field(&self) -> Result<Field> {
        Ok(Field::new(&self.name, self.arrow_data_type()?, true))
    }
}

/// Canonical Arrow `Struct { indices: List<UInt32>, values: List<Float32> }`
/// representing a Milvus `SparseFloatVector`.
pub fn sparse_vector_arrow_type() -> DataType {
    DataType::Struct(Fields::from(vec![
        Field::new(
            "indices",
            DataType::List(Arc::new(Field::new("item", DataType::UInt32, false))),
            false,
        ),
        Field::new(
            "values",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
            false,
        ),
    ]))
}

/// Parsed Milvus 3.0 collection schema.
#[derive(Debug, Clone, Default)]
pub struct MilvusSchema {
    pub fields: Vec<MilvusField>,
}

impl MilvusSchema {
    pub fn primary_key(&self) -> Option<&MilvusField> {
        self.fields.iter().find(|f| f.is_primary_key)
    }

    pub fn field_by_name(&self, name: &str) -> Option<&MilvusField> {
        self.fields.iter().find(|f| f.name == name)
    }
}

/// Decode a raw physical Arrow column read from Vortex/Parquet into its logical
/// Milvus 3.0 Arrow representation (handling `FloatVector` FixedSizeBinary,
/// `Int8Vector`, `SparseFloatVector`, `Timestamptz`, `JSON`, and `TEXT` LOBs).
pub async fn decode_milvus_column(
    raw: ArrayRef,
    field: &MilvusField,
    client: &StorageClient,
    segment_base_path: &str,
) -> Result<ArrayRef> {
    match field.data_type {
        MilvusDataType::FloatVector => {
            let dim = field.dim.ok_or_else(|| {
                Error::Manifest(format!("FloatVector field {:?} missing dim", field.name))
            })?;
            decode_float_vector(raw, dim)
        }
        MilvusDataType::Int8Vector => {
            let dim = field.dim.ok_or_else(|| {
                Error::Manifest(format!("Int8Vector field {:?} missing dim", field.name))
            })?;
            decode_int8_vector(raw, dim)
        }
        MilvusDataType::SparseFloatVector => decode_sparse_vector(raw),
        MilvusDataType::Timestamptz => decode_timestamptz(raw),
        MilvusDataType::Json => decode_json_column(raw),
        MilvusDataType::Text => {
            decode_lob_column(raw, client, segment_base_path, field.field_id).await
        }
        MilvusDataType::BinaryVector
        | MilvusDataType::Float16Vector
        | MilvusDataType::BFloat16Vector
        | MilvusDataType::Geometry => normalize_to_binary(raw),
        _ => Ok(raw),
    }
}

/// Materialize a missing column during schema evolution using declared
/// `default_value` when present, otherwise a typed `NullArray`.
pub fn materialize_missing_column(field: &MilvusField, row_count: usize) -> Result<ArrayRef> {
    let dt = field.arrow_data_type()?;
    let Some(default) = &field.default_value else {
        return Ok(new_null_array(&dt, row_count));
    };
    Ok(match (field.data_type, default) {
        (MilvusDataType::Bool, MilvusDefaultValue::Bool(v)) => {
            Arc::new(BooleanArray::from(vec![*v; row_count]))
        }
        (MilvusDataType::Int8, MilvusDefaultValue::Int32(v)) => {
            Arc::new(Int8Array::from(vec![*v as i8; row_count]))
        }
        (MilvusDataType::Int16, MilvusDefaultValue::Int32(v)) => {
            Arc::new(Int16Array::from(vec![*v as i16; row_count]))
        }
        (MilvusDataType::Int32, MilvusDefaultValue::Int32(v)) => {
            Arc::new(Int32Array::from(vec![*v; row_count]))
        }
        (MilvusDataType::Int64, MilvusDefaultValue::Int64(v)) => {
            Arc::new(Int64Array::from(vec![*v; row_count]))
        }
        (MilvusDataType::Float, MilvusDefaultValue::Float32(v)) => {
            Arc::new(Float32Array::from(vec![*v; row_count]))
        }
        (MilvusDataType::Double, MilvusDefaultValue::Float64(v)) => {
            Arc::new(Float64Array::from(vec![*v; row_count]))
        }
        (MilvusDataType::String | MilvusDataType::VarChar | MilvusDataType::Text, MilvusDefaultValue::String(v)) => {
            Arc::new(StringArray::from(vec![v.as_str(); row_count]))
        }
        (MilvusDataType::Json, MilvusDefaultValue::Bytes(b)) => {
            let s = std::str::from_utf8(b)
                .map_err(|e| Error::Integrity(format!("non-UTF8 JSON default_value: {e}")))?;
            Arc::new(StringArray::from(vec![s; row_count]))
        }
        (MilvusDataType::Timestamptz, MilvusDefaultValue::Timestamptz(us)) => Arc::new(
            TimestampMicrosecondArray::from(vec![*us; row_count]).with_timezone("UTC"),
        ),
        (MilvusDataType::Geometry, MilvusDefaultValue::Bytes(b)) => {
            Arc::new(BinaryArray::from(vec![b.as_slice(); row_count]))
        }
        _ => new_null_array(&dt, row_count),
    })
}

fn decode_float_vector(raw: ArrayRef, dim: usize) -> Result<ArrayRef> {
    if let DataType::FixedSizeList(item, list_dim) = raw.data_type()
        && *item.data_type() == DataType::Float32
        && *list_dim as usize == dim
    {
        return Ok(raw);
    }

    let expected_bytes = dim * 4;
    let rows = raw.len();
    let mut floats = Vec::with_capacity(rows * dim);
    let nulls = raw.nulls().cloned();

    extract_byte_rows(raw.as_ref(), |row_bytes| {
        match row_bytes {
            None => floats.extend(std::iter::repeat_n(0.0f32, dim)),
            Some(bytes) => {
                if bytes.len() != expected_bytes {
                    return Err(Error::Integrity(format!(
                        "FloatVector(dim={dim}) row has {} bytes, expected {expected_bytes}",
                        bytes.len()
                    )));
                }
                for chunk in bytes.chunks_exact(4) {
                    floats.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
        }
        Ok(())
    })?;

    let arr = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        dim as i32,
        Arc::new(Float32Array::from(floats)),
        nulls,
    )?;
    Ok(Arc::new(arr))
}

fn decode_int8_vector(raw: ArrayRef, dim: usize) -> Result<ArrayRef> {
    if let DataType::FixedSizeList(item, list_dim) = raw.data_type()
        && *item.data_type() == DataType::Int8
        && *list_dim as usize == dim
    {
        return Ok(raw);
    }

    let rows = raw.len();
    let mut vals = Vec::with_capacity(rows * dim);
    let nulls = raw.nulls().cloned();

    extract_byte_rows(raw.as_ref(), |row_bytes| {
        match row_bytes {
            None => vals.extend(std::iter::repeat_n(0i8, dim)),
            Some(bytes) => {
                if bytes.len() != dim {
                    return Err(Error::Integrity(format!(
                        "Int8Vector(dim={dim}) row has {} bytes, expected {dim}",
                        bytes.len()
                    )));
                }
                vals.extend(bytes.iter().map(|&b| b as i8));
            }
        }
        Ok(())
    })?;

    let arr = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Int8, false)),
        dim as i32,
        Arc::new(Int8Array::from(vals)),
        nulls,
    )?;
    Ok(Arc::new(arr))
}

/// Decode Milvus's packed SparseFloatVector binary layout:
/// repeated 8-byte little-endian `(u32 index, f32 value)` pairs.
fn decode_sparse_vector(raw: ArrayRef) -> Result<ArrayRef> {
    if matches!(raw.data_type(), DataType::Struct(_)) {
        return Ok(raw);
    }
    let DataType::Struct(struct_fields) = sparse_vector_arrow_type() else {
        unreachable!();
    };
    let indices_builder = ListBuilder::new(UInt32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::UInt32, false)));
    let values_builder = ListBuilder::new(Float32Builder::new())
        .with_field(Arc::new(Field::new("item", DataType::Float32, false)));
    let mut struct_builder = StructBuilder::new(
        struct_fields,
        vec![Box::new(indices_builder), Box::new(values_builder)],
    );

    extract_byte_rows(raw.as_ref(), |row_bytes| {
        match row_bytes {
            None => {
                struct_builder
                    .field_builder::<ListBuilder<UInt32Builder>>(0)
                    .unwrap()
                    .append(true);
                struct_builder
                    .field_builder::<ListBuilder<Float32Builder>>(1)
                    .unwrap()
                    .append(true);
                struct_builder.append(false);
            }
            Some(bytes) => {
                if bytes.len() % 8 != 0 {
                    return Err(Error::Integrity(format!(
                        "SparseFloatVector payload length {} is not a multiple of 8",
                        bytes.len()
                    )));
                }
                let ib = struct_builder
                    .field_builder::<ListBuilder<UInt32Builder>>(0)
                    .unwrap();
                for chunk in bytes.chunks_exact(8) {
                    ib.values()
                        .append_value(u32::from_le_bytes(chunk[0..4].try_into().unwrap()));
                }
                ib.append(true);

                let vb = struct_builder
                    .field_builder::<ListBuilder<Float32Builder>>(1)
                    .unwrap();
                for chunk in bytes.chunks_exact(8) {
                    vb.values()
                        .append_value(f32::from_le_bytes(chunk[4..8].try_into().unwrap()));
                }
                vb.append(true);
                struct_builder.append(true);
            }
        }
        Ok(())
    })?;

    Ok(Arc::new(struct_builder.finish()))
}

fn decode_timestamptz(raw: ArrayRef) -> Result<ArrayRef> {
    match raw.data_type() {
        DataType::Timestamp(TimeUnit::Microsecond, Some(_)) => Ok(raw),
        DataType::Int64 => {
            let arr = raw.as_primitive::<Int64Type>();
            let ts = TimestampMicrosecondArray::new(arr.values().clone(), arr.nulls().cloned())
                .with_timezone("UTC");
            Ok(Arc::new(ts))
        }
        other => Err(Error::Integrity(format!(
            "unexpected physical Arrow type {other:?} for Timestamptz"
        ))),
    }
}

fn decode_json_column(raw: ArrayRef) -> Result<ArrayRef> {
    match raw.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(raw),
        _ => {
            let mut builder = StringBuilder::with_capacity(raw.len(), raw.len() * 32);
            extract_byte_rows(raw.as_ref(), |row_bytes| {
                match row_bytes {
                    None => builder.append_null(),
                    Some(bytes) => {
                        let s = std::str::from_utf8(bytes).map_err(|e| {
                            Error::Integrity(format!("JSON column contains invalid UTF-8: {e}"))
                        })?;
                        builder.append_value(s);
                    }
                }
                Ok(())
            })?;
            Ok(Arc::new(builder.finish()))
        }
    }
}

fn normalize_to_binary(raw: ArrayRef) -> Result<ArrayRef> {
    match raw.data_type() {
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => Ok(raw),
        _ => {
            let mut items: Vec<Option<Vec<u8>>> = Vec::with_capacity(raw.len());
            extract_byte_rows(raw.as_ref(), |row_bytes| {
                items.push(row_bytes.map(|b| b.to_vec()));
                Ok(())
            })?;
            let refs: Vec<Option<&[u8]>> = items.iter().map(|o| o.as_deref()).collect();
            Ok(Arc::new(BinaryArray::from(refs)))
        }
    }
}

/// Extract row-by-row byte slices from any Arrow binary-like physical encoding
/// (`Binary`, `LargeBinary`, `BinaryView`, `FixedSizeBinary`, or Vortex's
/// `FixedSizeList<UInt8>`).
pub(crate) fn extract_byte_rows(
    array: &dyn Array,
    mut f: impl FnMut(Option<&[u8]>) -> Result<()>,
) -> Result<()> {
    match array.data_type() {
        DataType::Binary => {
            let arr = array.as_binary::<i32>();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row)))?;
                }
            }
        }
        DataType::LargeBinary => {
            let arr = array.as_binary::<i64>();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row)))?;
                }
            }
        }
        DataType::BinaryView => {
            let arr = array.as_binary_view();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row)))?;
                }
            }
        }
        DataType::FixedSizeBinary(_) => {
            let arr = array.as_fixed_size_binary();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row)))?;
                }
            }
        }
        DataType::FixedSizeList(item, dim) if *item.data_type() == DataType::UInt8 => {
            let arr = array.as_fixed_size_list();
            let width = *dim as usize;
            let raw_bytes: &Buffer = arr.values().as_primitive::<UInt8Type>().values().inner();
            let offset = arr.value_offset(0) as usize;
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    let start = offset + row * width;
                    f(Some(&raw_bytes.as_slice()[start..start + width]))?;
                }
            }
        }
        DataType::Utf8 => {
            let arr = array.as_string::<i32>();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row).as_bytes()))?;
                }
            }
        }
        DataType::Utf8View => {
            let arr = array.as_string_view();
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    f(None)?;
                } else {
                    f(Some(arr.value(row).as_bytes()))?;
                }
            }
        }
        other => {
            return Err(Error::Integrity(format!(
                "expected binary/vector physical Arrow column, got {other:?}"
            )));
        }
    }
    Ok(())
}

// --- Protojson deserialization helpers for Milvus 3.0 CollectionSchema ---

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ProtoDataType {
    Int(i32),
    Str(String),
}

#[derive(Debug, Deserialize)]
pub struct ProtoKeyValuePair {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Deserialize)]
pub struct ProtoValueField {
    pub bool_data: Option<bool>,
    pub int_data: Option<i32>,
    pub long_data: Option<ProtoInt64>,
    pub float_data: Option<f32>,
    pub double_data: Option<f64>,
    pub string_data: Option<String>,
    pub bytes_data: Option<String>,
    pub timestamptz_data: Option<ProtoInt64>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProtoInt64(pub i64);

impl<'de> Deserialize<'de> for ProtoInt64 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = ProtoInt64;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("int64 or decimal string")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<ProtoInt64, E> {
                Ok(ProtoInt64(v))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<ProtoInt64, E> {
                Ok(ProtoInt64(v as i64))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<ProtoInt64, E> {
                v.parse::<i64>()
                    .map(ProtoInt64)
                    .map_err(serde::de::Error::custom)
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Debug, Deserialize)]
pub struct ProtoFieldSchema {
    #[serde(default, alias = "fieldID")]
    pub field_id: Option<ProtoInt64>,
    pub name: String,
    #[serde(default)]
    pub is_primary_key: bool,
    #[serde(default)]
    pub is_dynamic: bool,
    #[serde(default)]
    pub nullable: bool,
    pub data_type: Option<ProtoDataType>,
    pub element_type: Option<ProtoDataType>,
    #[serde(default)]
    pub type_params: Vec<ProtoKeyValuePair>,
    #[serde(default)]
    pub external_field: Option<String>,
    #[serde(default)]
    pub default_value: Option<ProtoValueField>,
}

impl ProtoFieldSchema {
    pub fn into_milvus_field(self) -> Result<Option<MilvusField>> {
        let Some(raw_dt) = self.data_type else {
            return Ok(None);
        };
        let data_type = MilvusDataType::from_proto(&raw_dt)?;
        let element_type = match self.element_type {
            Some(ref et) => Some(MilvusDataType::from_proto(et)?),
            None => None,
        };
        let dim = self
            .type_params
            .iter()
            .find(|kv| kv.key == "dim")
            .and_then(|kv| kv.value.parse::<usize>().ok());
        let analyzer_params = self
            .type_params
            .iter()
            .find(|kv| kv.key == "analyzer_params")
            .map(|kv| kv.value.trim().to_string())
            .filter(|s| !s.is_empty());

        let default_value = self.default_value.and_then(|dv| {
            if let Some(v) = dv.bool_data {
                Some(MilvusDefaultValue::Bool(v))
            } else if let Some(v) = dv.int_data {
                Some(MilvusDefaultValue::Int32(v))
            } else if let Some(v) = dv.long_data {
                Some(MilvusDefaultValue::Int64(v.0))
            } else if let Some(v) = dv.float_data {
                Some(MilvusDefaultValue::Float32(v))
            } else if let Some(v) = dv.double_data {
                Some(MilvusDefaultValue::Float64(v))
            } else if let Some(v) = dv.string_data {
                Some(MilvusDefaultValue::String(v))
            } else if let Some(v) = dv.timestamptz_data {
                Some(MilvusDefaultValue::Timestamptz(v.0))
            } else {
                dv.bytes_data.map(|s| MilvusDefaultValue::Bytes(s.into_bytes()))
            }
        });

        Ok(Some(MilvusField {
            field_id: self.field_id.map(|id| id.0).unwrap_or(-1),
            name: self.name,
            data_type,
            is_primary_key: self.is_primary_key,
            is_dynamic: self.is_dynamic,
            nullable: self.nullable,
            dim,
            element_type,
            external_field: self.external_field.filter(|s| !s.is_empty()),
            default_value,
            analyzer_params,
        }))
    }
}
